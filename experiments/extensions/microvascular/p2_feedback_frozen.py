"""X9a. Use realized past actions, with no candidate outcome or new equilibrium."""
from pathlib import Path
from collections import deque
from time import perf_counter
import sys
import os
import json
import numpy as np
import torch

ROOT=Path(os.environ["GENFP_X9"])
X8=Path(os.environ["GENFP_X8"])
sys.path.extend((str(X8),str(Path(os.environ["GENFP_X7"])/"experiments/extensions/microvascular")))
from p2_assess_pair_run import no_solve, source, sha, read, panels, ops, pack, save
from p2_assess_pair_core import compare, margin, key, RESERVE, TOL, TIE
from p2_trace_blocks import OUT


def check_residual(a,g,flow):
    # A single feasible flux trial. This diagnostic never modifies an action.
    current=a["q_pair"]
    e=a["edge"]
    u,v=a["u"],a["v"]
    G,gy=a["G"],a["gx"]
    n,b=e.shape
    net=np.zeros((n,2,a["free"].shape[1]))
    trial=np.zeros_like(current)
    for j in range(2):
        for x,s in ((u,1.),(v,-1.)):
            np.add.at(net[:,j],(np.arange(n)[:,None],x),current[:,j]*s*e)
        pulse=torch.from_numpy((gy[:,j]-G)*a["drop"])
        psi=flow.approx(torch.from_numpy(G),flow.net(pulse))
        dp=a["drop"]-flow.drop(psi).numpy()
        trial[:,j]=gy[:,j]*dp
        np.testing.assert_allclose(G*dp+pulse.numpy(),current[:,j],rtol=1.e-10,atol=1.e-10)
    net*=a["free"][:,None,:]
    fixed=g.fixed_mask.numpy()
    feasible=current.copy()
    for i in range(n):
        graph=[[] for _ in range(net.shape[-1])]
        for k in np.flatnonzero(e[i]):
            h,l=u[i,k],v[i,k]
            graph[h].append((l,k,-1.))
            graph[l].append((h,k,1.))
        seeds=np.flatnonzero(fixed[i])
        wave=deque(seeds)
        seen=set(seeds)
        arcs=[]
        while wave:
            parent=wave.popleft()
            for child,k,sign in sorted(graph[parent]):
                if child in seen:
                    continue
                seen.add(child)
                wave.append(child)
                arcs.append((child,parent,k,sign))
        assert len(arcs)==int(a["free"][i].sum())
        for child,parent,k,sign in reversed(arcs):
            r=net[i,:,child]
            feasible[i,:,k]-=sign*r
            net[i,:,parent]+=r
    for j in range(2):
        assert float(flow.net(torch.from_numpy(feasible[:,j])).abs().max())<1.e-9
    energy=np.sum((feasible-trial)**2/np.where(gy>0,gy,1.),axis=-1)
    center=.5*(trial+feasible)
    radius=.5*np.sqrt(gy*energy[:,:,None])
    cap=a["cap"][:,None]
    bottom=np.maximum(abs(center)-radius,0.)
    top=abs(center)+radius
    sure=cap&(bottom>=a["floor"][:,None]-TOL)
    bad=cap&(top<a["floor"][:,None]-TOL)
    status=(sure|~cap).all(2).astype(np.int8)-bad.any(2).astype(np.int8)
    return dict(cert_center=center,cert_radius=radius,cert_sure=sure,cert_bad=bad,cert_state=status)


def prepare(slot,meta,groups):
    g=groups[meta["split"]][0]["D"]
    hist,_=source(meta["label"],meta["split"],meta["policy"])
    name=X8/(slot+"_choice.npz")
    assert sha(name)==meta["choice"]
    with np.load(name) as fp:
        a={k:fp[k] for k in fp.files}
    i,t=a["index"],a["t"]
    n=len(i)
    assert (t>=1).all()
    graph=g.slice(torch.from_numpy(i))
    flow=ops.Flow(graph)
    co=graph.coordinates()
    with np.load(hist) as record:
        # Previous allocation and current realized one, before this decision.
        before=lambda k: torch.from_numpy(record[k][i,t-1])
        G,q0,p0=before("G"),before("Q"),before("P")
        x0,x1=before("x"),torch.from_numpy(a["x"])
        np.testing.assert_array_equal(a["x"],record["x"][i,t])
        np.testing.assert_array_equal(a["q"],record["Q"][i,t])
        for j,anchor in enumerate((record["qs"],record["qf"])):
            np.testing.assert_allclose(anchor[i,t],a[("q_s","q_f")[j]],rtol=0,atol=1.e-12)
    nominal0=ops.nominal(graph,co,x0).masked_fill(~flow.edge,1.)
    nominal1=ops.nominal(graph,co,x1)
    pulse=G*flow.drop(p0)*(nominal1-nominal0)/nominal0
    forecast=q0+flow.response(G,pulse)
    error=((torch.from_numpy(a["q"]).abs()-forecast.abs())/flow.scale).masked_fill(~flow.cap,0.)
    j=int(meta["policy"]=="z")
    link=np.where(i[1:]==i[:-1])[0]
    assert np.all(t[link+1]==t[link]+1)
    np.testing.assert_allclose(a["x"][link+1],a["y"][link,j],rtol=0,atol=1.e-11)
    deviation=float(abs(forecast[link+1].numpy()-a["q_pair"][link,j]).max())
    assert deviation<1.e-9
    raw=margin(torch.from_numpy(a["q_pair"]),flow.cap[:,None],flow.min[:,None])
    reserve=torch.from_numpy(a["m0"]).clamp(0,RESERVE)[:,None]
    mean=error.sum(1,keepdim=True)/flow.cap.sum(1,keepdim=True)
    mean=mean*flow.cap.double()
    roll=error.clone()
    for k in range(n):
        roll[k,flow.cap[k]]=torch.roll(error[k,flow.cap[k]],1)
    terms={"pair":torch.zeros_like(error),"err":error,"mean":mean,"roll":roll,"flip":-error}
    block=dict(index=i,time=t,prior=forecast,first=np.r_[True,i[1:]!=i[:-1]])
    for rule,delta in terms.items():
        charge=raw+delta[:,None]
        torch.testing.assert_close(charge[:,1]-charge[:,0],raw[:,1]-raw[:,0])
        criteria=key(charge,reserve,torch.from_numpy(a["cost"]))
        block["correction_"+rule]=delta
        block["take_"+rule]=compare(criteria)
    np.testing.assert_array_equal(block["take_pair"].numpy(),a["use_Pair"])
    tiny=None
    if j==0:
        ts=perf_counter()
        block.update(check_residual(a,graph,flow))
        tiny=perf_counter()-ts
    digest=pack(ROOT/(slot+"_past.npz"),**block)
    return dict(count=n,joined=len(link),deviation=deviation,residual_seconds=tiny,sha=digest,
                source=sha(hist),choice=meta["choice"])


if __name__=="__main__":
    plan=ROOT/"GENFP_MICRO_FEEDBACK_2026-12-15.md"
    torch.set_num_threads(1)
    assert sha(plan)=="c8e5ed4e567a448a8c234b184dca6eec6aab501cc36b1fbce42c4390451406ef"
    assert sha(X8/"choices.json")=="42a74e42867ce752f7381d95517ac8441a8c163930281ba86af2346a0c97cfaa"
    assert sha(OUT/"extract/verified.json")=="9417a56d516edbc22aa545296fff3c2e51281fd8d457d9947e19eef226f98aba"
    prev=read(X8/"choices.json")
    assert sha(X8/"p2_assess_pair_core.py")==prev["stamp"]["evaluator"]
    assert not (ROOT/"past.json").exists()
    items={}
    with no_solve(),torch.no_grad():
        groups=panels()
        for slot,meta in prev["runs"].items():
            items[slot]=prepare(slot,meta,groups)
    total=sum(v["count"] for v in items.values())
    links=sum(v["joined"] for v in items.values())
    assert total==4072 and links==3536
    save(ROOT/"past.json",dict(plan=sha(plan),code=sha(Path(__file__)),source=sha(X8/"choices.json"),
          additional_solves=0,total=total,links=links,items=items))
    print("PAST SEALED",sha(ROOT/"past.json"),total,links)

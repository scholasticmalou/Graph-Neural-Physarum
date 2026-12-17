"""P2-X2: negative cases, independent mass and derivative tests, then CPU/CUDA agreement."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
import torch
from p2_x2 import (ROOT,PREV,PLAN,SOURCE,ARMS,base,old,load,ready,sha,read,save,Flow,
    count,propose,solve,dose,targets,local,tv,check_mass,allocate,soft_side,signals)
from p2_x_core import preview,raises,reorder
from p2_x_exchange import choose


def signature():
    assert sha(PREV/"finished.json")==SOURCE
    sig=read(PREV/"finished.json")["stamp"]
    assert sig["tests"]==ready() and sig["run"]==sha(PREV/"p2_x_run.py")
    return dict(old=SOURCE,protocol=sha(PLAN),program=sha(ROOT/"p2_x2.py"),checks=sha(Path(__file__)))


def finite(fn,args,directions,eps):
    active=[v.detach().requires_grad_() for v in args]
    loss=fn(*active)
    grads=torch.autograd.grad(loss,active)
    assert all(torch.isfinite(v).all() for v in grads)
    grad=sum((g*v).sum() for g,v in zip(grads,directions,strict=True))
    high,low=[fn(*(v+sign*eps*d for v,d in zip(args,directions,strict=True))) for sign in (1,-1)]
    fd=(high-low)/(2*eps)
    torch.testing.assert_close(grad,fd,atol=3.e-7,rtol=3.e-5)
    assert abs(float(grad))>1.e-9
    return dict(grad=float(grad),fd=float(fd),abs=float(abs(grad-fd)))


def structure(device):
    def arr(v):
        return torch.as_tensor([v],dtype=torch.double,device=device)
    s=arr([.06,.18,.12,.2,.24,.2])
    f=arr([.15,.23,.18,.16,.16,.12])
    c=arr([.3,.03,.16,.005,.4,-.04])
    mid=arr([.5])[0]
    raises(lambda:allocate(s+.01,f,c,mid))
    raises(lambda:allocate(s,f,c,mid+1))
    raises(lambda:allocate(s,f,c*torch.nan,mid,True))
    raises(lambda:allocate(s,arr([-.1,.1,.2,.2,.3,.3]),c,mid,True))
    raises(lambda:check_mass(f,s,f,mid))
    for t in (0.,1.e-15,.18,.5,.79,1.-1.e-15,1.):
        theta=arr([t])[0]
        for soft in (False,True):
            for ff in (f,s,s+(f-s)*1.e-12):
                y=allocate(s,ff,c,theta,soft)
                check_mass(y,s,ff,theta)
                yy=allocate(s,ff,0*c,theta,soft)
                torch.testing.assert_close(yy,s+t*(ff-s),atol=1.e-12,rtol=0.)
                if t in (0.,1.):
                    assert torch.equal(y,ff if t else s)
            inputs=[v.clone().requires_grad_() for v in (s,s,c,theta)]
            grad=torch.autograd.grad(allocate(*inputs,soft=True).square().sum(),inputs)
            assert all(torch.isfinite(v).all() for v in grad)
    torch.testing.assert_close(allocate(s,f,c,mid),choose(s,f,c)[0])
    b=arr([.04,.09,.12,.08])
    scores=arr([.5,.9,.35,1.3])
    th=arr([.62])[0]
    probe=arr([-.2,.4,1.2,.15])
    diff={}
    for j,key in enumerate(("capacity","score","theta")):
        args=[b,scores,th]
        dirs=[torch.zeros_like(v) for v in args]
        dirs[j]=[arr([.12,-.08,.04,-.03]),arr([.2,.4,-.25,.06]),arr([.3])[0]][j]
        diff[key]=finite(lambda *z:(soft_side(*z)*probe).sum(),args,dirs,1.e-6)
    def via_theta(a,d,e):
        return (soft_side(b,scores,dose(a,d,e)[0])*probe).sum()
    diff["service"]=finite(via_theta,[arr([k])[0] for k in (.08,.033,.001)],
                          [arr([k])[0] for k in (0.,.5,-.1)],1.e-7)
    wide=dose(arr([1]),arr([.1]),arr([1]))[0]
    weak=dose(arr([-.1]),arr([.4]),arr([-.1]))[0]
    rescue=dose(arr([-.1]),arr([-.6]),arr([-.1]))[0]
    assert wide.item()>.9999 and weak.item()<.01 and rescue.item()>.9999
    q=arr([.5,.5,.5,.5,.5,0])
    flag=arr([1,1,1,1,1,0]).bool()
    toy=SimpleNamespace(cap=flag,min=q,scale=q.clamp_min(.1))
    v=arr([.65,.72,.72,.95,.86,0])
    _,w,info=targets(toy,v,v,v)
    assert torch.equal(info["members"],arr([1,1,1,0,0,0]).bool())
    _,w,info=targets(toy,q,q,q)
    torch.testing.assert_close(w,arr([.2,.2,.2,.2,.2,0.]))
    for v in (0.*q,1.e4*q,arr([0,.01,.02,.03,.7,0])):
        _,w,info=targets(toy,v,v,v)
        assert torch.isfinite(w).all() and not w[~flag].any()
        assert info["members"][flag&(v<q)].all()
        assert abs(w.sum()-1.)<1.e-12
    return diff


def gate(device):
    sign=signature()
    tests=structure(device)
    train=base.data()
    graph,occ=base.material_batch(train,base.events(),"damage_cond",0,
                       base.batch_plan(0,"damage_cond")[0][0],device)
    m=load("damage_gated",0).to(device)
    assert occ is not None and occ.any()
    records=[]
    with count() as costs:
        for mask in (None,occ):
            # Hold the training graph fixed; the mask is never passed into the selectors.
            g=graph
            co=g.coordinates()
            x=old.start(g)
            obs=solve(g,co,x,mask)
            flow=Flow(g)
            s,f,_=propose(m,g,base.topology(g),co,x,obs,None)
            indices=torch.arange(x.shape[-1]-1,-1,-1,device=device)
            alt=reorder(replace(g,edge_index=g.edge_index.flip(1)),indices)
            altflow=Flow(alt)
            other=solve(alt,alt.coordinates(),x[:,indices],None if mask is None else mask[:,indices])
            ys={}
            with patch.object(torch.linalg,"solve",side_effect=AssertionError("illegal physical query")):
                r,baseline=preview(flow,g,co,x,obs,s,f)
                for arm in ARMS:
                    y,rec=local(flow,g,co,x,obs,s,f,arm)
                    co.require_feasible(y)
                    mirror,_=local(altflow,alt,alt.coordinates(),x[:,indices],other,s[:,indices],f[:,indices],arm)
                    torch.testing.assert_close(y[:,indices],mirror,atol=1.e-9,rtol=1.e-7)
                    assert not y[~g.edge_mask].any()
                    if arm=="ra":
                        torch.testing.assert_close(rec["credit"],baseline["credit"])
                        torch.testing.assert_close(allocate(s,f,rec["credit"],torch.full_like(tv(s,f),.5)),r)
                    ys[arm]=y
                    records.append(dict(arm=arm,theta=rec["theta"].tolist(),y=y.tolist(),
                                err=float(rec["err"].max()),count=rec["members"].sum(1).tolist()))
                assert tv(ys["ha"],ys["aq"]).max()>1.e-9
                def full_chain(alpha):
                    # Move a fixed fraction towards the opposite endpoint to stay in the same sign chamber.
                    a=s+alpha[:,None]*(f-s)
                    y,_=local(flow,g,co,x,obs,a,f,"soft")
                    return (y*torch.sin(indices.to(y))).sum()
                value=torch.full_like(tv(s,f),.07)
                tests["chain_"+str(mask is not None)]=finite(full_chain,[value],[torch.ones_like(value)],2.e-6)
            # X-Q is only an offline adjoint control.
            ss=solve(g,co,s,mask)
            sf=solve(g,co,f,mask)
            _,c,bill=signals(flow,obs["Q"],ss["Q"],sf["Q"],(sf["G"]-ss["G"])*ss["dP"],sf["G"],True,True)
            assert bill["residual"].max()<1.e-8
    assert costs["equilibria"]==64 and costs["adjoints"]==16
    save(ROOT/f"gate_{device}.json",dict(signature=sign,records=records,costs=costs,
                tests=tests,torch=str(torch.__version__)))
    print("PASS",device,tests,costs)


def confirm():
    a,b=[read(ROOT/f"gate_{t}.json") for t in ("cpu","cuda")]
    assert a["signature"]==b["signature"]==signature()
    assert len(a["records"])==len(b["records"])==10
    for v,w in zip(a["records"],b["records"],strict=True):
        assert v["arm"]==w["arm"] and v["count"]==w["count"]
        for key in ("theta","y"):
            np.testing.assert_allclose(v[key],w[key],rtol=1.e-7,atol=1.e-9)
    for k,v in a["tests"].items():
        np.testing.assert_allclose(v["grad"],b["tests"][k]["grad"],atol=1.e-7,rtol=1.e-6)
    return dict(sig=a["signature"],cpu=sha(ROOT/"gate_cpu.json"),cuda=sha(ROOT/"gate_cuda.json"))


if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1]=="check":
        print("VERIFIED",confirm())
    else:
        assert sys.argv[1] in ("cpu","cuda")
        gate(sys.argv[1])

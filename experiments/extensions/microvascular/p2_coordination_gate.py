"""Training-only structural, directional and full-unroll checks for X9b."""
from pathlib import Path
import numpy as np
import torch

from p2_coordination import (BASE, X5, ROOT, OUT, T, TOL, DELTA, MODES, JOBS,
                             contract, new_state, plan, rollout, ops, save, read, census,
                             shaped, linear_trace, backward, state, sha)


def params():
    return dict(inputs=contract(),admit=sha(Path(__file__)))


def distribution(v):
    z=np.sort(np.abs(v).reshape(-1))[::-1]
    assert len(z) and np.isfinite(z).all() and z.sum()>0.
    return dict(n=len(z),maximum=z[0],peak=z[0]/z.sum(),top=z[:int(np.ceil(len(z)*.01))].sum()/z.sum())


def signal_check(device):
    vals=torch.linspace(-.75,.75,60,dtype=torch.double,device=device).reshape(15,4)
    m=vals.clone().requires_grad_()
    e=(-vals*.2).requires_grad_()
    value=shaped(m,e)
    gm,ge=torch.autograd.grad(value.sum(),(m,e))
    assert (gm<=0).all() and (ge>=0).all() and torch.isfinite(value).all()
    assert T*gm.abs().max()<=1.+.5/DELTA and T*ge.max()<=.25
    assert torch.autograd.gradcheck(shaped,(m,e),eps=1.e-6,atol=1.e-6,fast_mode=True)
    slip=torch.full((15,3),.3,device=device,dtype=torch.double)
    slip[[0,7,14],torch.arange(3)]=-.02
    cost=shaped(slip,torch.zeros_like(slip))
    assert cost[2]>cost[1]>cost[0]
    return dict(slope=float(T*gm.abs().max()),order=cost.tolist())


def setup(device):
    m,net=new_state("sq0")
    m=m.to(device)
    net=net.to(device)
    g0,blocked,keys=next(census(0))
    subset=torch.tensor([0,1,4,6,14,15,18,20])
    return m,net,g0.slice(subset).to(device),blocked[subset].to(device)


def verify_recurrence(run,g):
    flow=ops.Flow(g)
    co=g.coordinates()
    act,frames=run["actions"],run["frames"]
    assert not act[0]["error"].any()
    peak=0.
    for t,r in enumerate(act):
        if not t:
            continue
        prev=frames[t-1]
        x0=ops.nominal(g,co,prev["x"]).masked_fill(~flow.edge,1.)
        x1=ops.nominal(g,co,frames[t]["x"])
        y=prev["G"]*(x1/x0-1.)*flow.drop(prev["P"])
        pred=prev["Q"]+flow.response(prev["G"],y)
        delta=((frames[t]["Q"].abs()-pred.abs())/flow.scale).masked_fill(~flow.cap,0.)
        torch.testing.assert_close(delta,r["error"],rtol=1.e-9,atol=1.e-10)
        peak=max(peak,float(delta.abs().max()))
    assert peak>1.e-5
    return peak


def structural(device):
    m,net,g,occ=setup(device)
    pre=state(m.state_dict())
    calls=[]
    def observe(flag="gru",graph=g,mask=occ):
        r=rollout(m,net,flag,"sq",graph,mask,True)
        calls.append(r["info"])
        return r
    refs=[]
    with torch.no_grad():
        for mode in MODES:
            ref=observe(mode)
            assert (torch.stack([u["theta"] for u in ref["actions"]])==.5).all()
            refs.append(torch.stack([v["x"] for v in ref["frames"]]))
        for r in refs[1:]:
            assert torch.equal(r,refs[0])
        net.output.weight.copy_(torch.linspace(-.03,.03,51,dtype=torch.double,device=device)[None])
        normal=observe()
        peak=verify_recurrence(normal,g)
        reverse=torch.arange(g.edge_mask.shape[1]-1,-1,-1,device=device)
        mod=ops.reorder(g,reverse)
        mod.edge_index.copy_(mod.edge_index.flip(1))
        rotated=observe("gru",mod,occ[:,reverse])
        ordinary=lambda r,n:torch.stack([a[n] for a in r["actions"]])
        torch.testing.assert_close(ordinary(normal,"theta"),ordinary(rotated,"theta"),rtol=1.e-6,atol=1.e-7)
        torch.testing.assert_close(ordinary(normal,"error"),ordinary(rotated,"error")[:,:,reverse],rtol=1.e-6,atol=1.e-6)
        assert torch.equal(normal["ok"],rotated["ok"])
        assert not ordinary(observe("loss"),"design")[...,16:].any()
        assert not ordinary(observe("err"),"design")[...,19:].any()
    with linear_trace(net) as cache:
        r=observe()
    theta=r["actions"][0]["theta"]
    chain=torch.autograd.grad(r["ell"][-1].sum(),theta,retain_graph=True)[0]
    assert torch.isfinite(chain).all() and chain.abs().max()>1.e-10
    g1,g2=torch.autograd.grad(r["loss"].sum(),(r["actions"][1]["error"],
                                                r["actions"][1]["hidden"]),retain_graph=True)
    assert g1.abs().max()>0. and g2.abs().max()>0.
    raw=backward(net,r,cache)
    assert raw["per"][:,-36:-33].abs().max()>0 and raw["per"][:,-33:-1].abs().max()>0
    assert raw["per"][:,:-52].abs().max()>0
    # An isolated last decision has a smooth physical map on the selected branch.
    def derivative(u):
        slot=[0]
        def change(module,args,out):
            slot[0]+=1
            return out+u if slot[0]==15 else out
        hook=net.output.register_forward_hook(change)
        try:
            y=observe()["loss"].sum()
        finally:
            hook.remove()
        return y
    u=torch.zeros((),device=device,dtype=torch.double,requires_grad=True)
    analytic=torch.autograd.grad(derivative(u),u)[0]
    with torch.no_grad():
        approx=(derivative(1.e-5)-derivative(-1.e-5))/2.e-5
    torch.testing.assert_close(analytic,approx,rtol=3.e-5,atol=1.e-7)
    assert state(m.state_dict())==pre
    return dict(device=device,onset=signal_check(device),steps=len(calls),
            solves=sum(c["ledger"]["all_systems"] for c in calls),
            peak=peak,velocity=float(chain.abs().max()),error_norm=float(g1.norm()),hidden_norm=float(g2.norm()),
            derivative=float(analytic),finite=float(approx),theta=ordinary(normal,"theta").tolist())


def launch():
    torch.set_num_threads(1)
    lock=params()
    OUT.mkdir(exist_ok=True)
    assert not (OUT/"structure.json").exists()
    trials={dev:structural(dev) for dev in ("cpu","cuda")}
    delta=float(np.max(abs(np.array(trials["cpu"]["theta"])-trials["cuda"]["theta"])))
    assert delta<1.e-6
    save(OUT/"structure.json",dict(stamp=lock,devices=trials,delta=delta))
    print("STRUCTURE",delta,{k:t["derivative"] for k,t in trials.items()},flush=True)


if __name__=="__main__":
    launch()

"""Fidelity gates and same-environment anchor for the X4 factorial study."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from p2_factors import (OUT, X3, ARMS, SEEDS, Frozen, ops, old, count, state, head, sha, read,
    save, signature, check_ledger, plan, rollout, objectives, loss, forecast, decision)
from p2_suffix import reject, losses
from p2_suffix_timing import onset


def stamp():
    return dict(code=sha(Path(__file__)),inputs=signature())


def tests(device):
    tensor=lambda a:torch.tensor(a,dtype=torch.double,device=device)
    z=np.stack((np.zeros(15),np.full(15,np.log(2)),np.full(15,.03),np.eye(15)[0]*.03,
                np.eye(15)[14]*.03,np.linspace(.02,0,15)))
    x=np.linspace(-.5,.5,15)[None].repeat(len(z),0)
    e,p=tensor(x.T).requires_grad_(),tensor(z.T).requires_grad_()
    reject(lambda:objectives(e,-p))
    reject(lambda:objectives(e[:12],p[:12]))
    obj=objectives(e,p)
    old_value=losses(z,x)["old"]
    np.testing.assert_allclose(obj["old"].detach().cpu(),old_value,rtol=0.,atol=1.e-12)
    for label,rule in (("time","exp_time"),("tol","tol_time")):
        score,dg,df=onset(z,x,rule)
        g,f=torch.autograd.grad(obj[label].sum(),(p,e),retain_graph=True)
        assert torch.isfinite(g).all() and torch.isfinite(f).all()
        for u,v in ((obj[label],score),(g.T,dg),(f.T,df)):
            np.testing.assert_allclose(u.detach().cpu().numpy(),v,rtol=1.e-8,atol=1.e-9)
    assert obj["time"][3]<obj["time"][4]
    alpha=tensor(1.).requires_grad_()
    def directional(a):
        return loss(e+(a-1)*.1,p*a,"time")[2:].sum()
    v=torch.autograd.grad(directional(alpha),alpha)[0]
    with torch.no_grad():
        fd=(directional(1.+1.e-5)-directional(1.-1.e-5))/2.e-5
        torch.testing.assert_close(v,fd,atol=2.e-8,rtol=1.e-6)
    return abs(v-fd).item()


@torch.no_grad()
def structure(m,g,occ,device):
    co=g.coordinates()
    start=old.start(g)
    sol=ops.solved(g,co,occ,start)
    assert torch.allclose(*sol["Q"].chunk(2),atol=1.e-8,rtol=1.e-8)
    # Same field, replace two pressure terminals by their present net injections.
    d=g.slice(torch.arange(4,device=device))
    dm=occ[:4]
    mix=ops.control(d,{"Q":sol["Q"][:4]},(0,3))
    cases=[]
    for b,mask in ((g,occ),(mix,dm)):
        x=old.start(b)
        chart=b.coordinates()
        current=ops.solved(b,chart,mask,x)
        s,f,_=ops.propose(m,b,ops.topology(b),chart,x,current,None)
        flow=ops.Flow(b)
        idx=torch.arange(x.shape[1]-1,-1,-1,device=device)
        other=ops.reorder(old.replace(b,edge_index=b.edge_index.flip(1)),idx)
        rev=ops.solved(other,other.coordinates(),mask[:,idx],x[:,idx])
        with patch.object(torch.linalg,"solve",side_effect=AssertionError("extra preview solve")):
            y=forecast(flow,b,chart,x,current,s,f,False)
            z=forecast(flow,b,chart,x,current,s,f,True)
            for a,t in zip(y[:3],z[:3],strict=True):
                assert torch.equal(a,t)
            anchored=b.fixed_mask.sum(1)==1
            assert torch.equal(y[-1][~anchored],z[-1][~anchored])
            if anchored.any():
                assert ((z[-1]-y[-1]).abs()[anchored]>1.e-6).all()
            assert not forecast(flow,b,chart,x,current,s,s,True)[-1].any()
            noanchor=old.replace(b,fixed_mask=torch.zeros_like(b.fixed_mask))
            reject(lambda:forecast(flow,noanchor,chart,x,current,s,f,True))
            mirror=forecast(ops.Flow(other),other,other.coordinates(),x[:,idx],rev,s[:,idx],f[:,idx],True)
            torch.testing.assert_close(mirror[-1],z[-1],rtol=1.e-7,atol=1.e-10)
            gx=ops.nominal(b,chart,x).masked_fill(~b.edge_mask,1.)
            def upper(v):
                gz=ops.nominal(b,chart,v).masked_fill(~b.edge_mask,1.)
                return ((current["Q"]**2/current["G"].masked_fill(~b.edge_mask,1.))*(gx/gz)).sum(1)
            ps,pf=upper(s),upper(f)
            torch.testing.assert_close(z[-1][anchored],(2*(ps-pf)/(ps+pf))[anchored])
            cases.append(dict(anchors=b.fixed_mask.sum(1).tolist(),before=y[-1].tolist(),after=z[-1].tolist()))
    return cases


def gate(device):
    inputs=stamp()
    torch.set_num_threads(1)
    m=Frozen(0).to(device)
    check=tests(device)
    _,g,occ=next(plan(0))
    g,occ=g.to(device),occ.to(device)
    assert occ.any()
    with count() as setup:
        cases=structure(m,g,occ,device)
    anchor=read(X3/"gate_cpu.json")["runs"]
    info=[]
    for j,arm in enumerate(ARMS):
        net=head(0).to(device)
        h0=state(m.state_dict())
        with count() as ledger:
            e,p,ok,rows,records=rollout(m,net,arm,g,occ,True,True)
            oldloss=loss(e,p,"old").mean()
            l=loss(e,p,"time").mean()
            through=torch.autograd.grad(e[-1].sum(),rows[0]["theta"],retain_graph=True)[0]
            early=torch.autograd.grad(l,rows[0]["theta"],retain_graph=True)[0]
            l.backward()
        check_ledger(ledger,8)
        assert all(torch.isfinite(k.grad).all() for k in net.parameters())
        assert early.abs().max()>0 and net.merge[-1].weight.grad.norm()>0
        assert state(m.state_dict())==h0 and not any(v.grad is not None for v in m.parameters())
        assert len(rows)==15 and all((v["theta"]==.5).all() for v in rows)
        assert not rows[0]["features"][...,1].any()
        for a,b in zip(rows,rows[1:]):
            torch.testing.assert_close(b["features"][...,1],b["features"][...,0]-a["features"][...,0])
        expected=anchor[j]
        assert arm==expected["arm"]
        np.testing.assert_allclose(oldloss.item(),expected["loss"],atol=1.e-9,rtol=1.e-8)
        np.testing.assert_allclose(records[-1]["power"].detach().cpu(),expected["last"],atol=1.e-7,rtol=1.e-7)
        np.testing.assert_allclose(through.detach().cpu(),expected["through"],atol=1.e-6,rtol=1.e-6)
        info.append(dict(arm=arm,loss=oldloss.item(),time=l.item(),first=early.tolist(),last=through.tolist(),
                         hist_error=max(abs(through.detach().cpu().numpy()-np.asarray(expected["through"]))),
                         head_grad=net.merge[-1].weight.grad.norm().item(),systems=ledger))
    save(OUT/f"gate_{device}.json",dict(lock=inputs,torch=str(torch.__version__),device=device,cases=cases,
         setup=setup,checks=info,difference=check))
    print("GATE",device,check,[(v["loss"],v["head_grad"]) for v in info],flush=True)


def checked():
    d=[read(OUT/f"gate_{dev}.json") for dev in ("cpu","cuda")]
    assert d[0]["lock"]==d[1]["lock"]==stamp()
    for x,y in zip(d[0]["checks"],d[1]["checks"],strict=True):
        for k in ("loss","time","first","last","head_grad"):
            np.testing.assert_allclose(x[k],y[k],rtol=1.e-5,atol=1.e-6)
    for x,y in zip(d[0]["cases"],d[1]["cases"],strict=True):
        np.testing.assert_allclose(x["after"],y["after"],rtol=1.e-8,atol=1.e-9)
    return dict(stamp=d[0]["lock"],gates=[sha(OUT/f"gate_{dev}.json") for dev in ("cpu","cuda")])


if __name__=="__main__":
    for dev in ("cpu","cuda"):
        gate(dev)
    print("PASS",checked()["gates"],flush=True)

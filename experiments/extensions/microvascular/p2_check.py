"""Frozen P2 precheck. Import the sealed MicroO implementation, not a reimplementation."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json
import sys

import torch

ROOT = Path(__file__).resolve().parent
BASE = Path("/mnt/data01/Zhangxuheng/bioai_micro_o_20261214_Fnb3zb")
sys.path.insert(0, str(BASE))
import run_micro_o as old
from genfp_micro_o import metric, topology, project, solve, physics
from src.genfp_global_service import service_features

TOL = old.TOL
assert TOL == 1e-6
sha, state, read, save = old.sha256_file, old.sha256_tensors, old.read, old.save
assert sha(BASE/"sealed.json") == "92b7c246796f4ea6ece931ae2a91c449177145bf56612e25e30801d05979cacd"
SEAL = read(BASE/"sealed.json")
PLAN = ROOT/"GENFP_MICRO_P2_PRECHECK_2026-12-14.md"


def signature():
    for s in (0,1):
        rec=SEAL[str(s)]
        assert old.sources()==rec["code"]
        assert sha(BASE/f"o{s}"/"history.json")==rec["log"]
        assert sha(BASE/f"o{s}"/rec["file"])==rec["weights"]
    files = [PLAN,Path(__file__),BASE/"sealed.json"]
    files += [BASE/f"o{s}"/f"e{k}.pt" for s in (0,1) for k in (1,4,12)]
    return {p.relative_to(p.parent.parent).as_posix():sha(p) for p in files}


def data():
    g=old.data(old.archive(),"train_64")
    assert g.batch_size==64 and not g.node_inflow.any()
    assert g.fixed_mask[:,:4].all() and not g.fixed_mask[:,4:].any()
    assert (g.capillary_mask.sum(1)>0).all()
    return g


def model(s,epoch="sealed",device="cpu"):
    m=old.init(s)
    rec=SEAL[str(s)]
    assert state(m.state_dict())==rec["initial"]
    if epoch!="init":
        filename=rec["file"] if epoch=="sealed" else f"e{epoch}.pt"
        m.load_state_dict(torch.load(BASE/f"o{s}"/filename,weights_only=True))
    return m.to(device).eval()


@contextmanager
def meter():
    # Count actual direct solves, including those reached through the old rollout.
    stats=Counter()
    native=physics.solve_microvascular_flow
    def counted(diam,g,*args,**kwargs):
        stats["calls"]+=1
        stats["systems"]+=g.batch_size
        result=native(diam,g,*args,**kwargs)
        assert torch.isfinite(result["P"]).all() and result["mass_residual"].max()<1.e-8
        stats["mass_max"]=max(stats["mass_max"],float(result["mass_residual"].detach().max()))
        return result
    with patch.object(physics,"solve_microvascular_flow",counted):
        yield stats


def injections(g,sol):
    return (sol["Q"][:,None] @ topology(g).full_incidence(torch.float64)).squeeze(1)


def flow_boundary(g,initial,anchor=0):
    """Prescribe x0 terminal currents once. Never recompute after a proposed move."""
    assert not g.node_inflow.any() and g.fixed_mask[:,anchor].all()
    flow=injections(g,initial).detach()
    assert flow.masked_fill(g.fixed_mask,0.).abs().max()<1e-8
    fixed=torch.zeros_like(g.fixed_mask)
    fixed[:,anchor]=True
    return replace(g,fixed_mask=fixed,bc_pressure=g.bc_pressure.masked_fill(~fixed,0.),
                   node_inflow=flow.masked_fill(~g.fixed_mask | fixed,0.))


def chi(g,sol):
    """Fraction of absolute external exchange that is prescribed on free nodes."""
    b=injections(g,sol)
    return (g.node_inflow.masked_fill(g.fixed_mask,0.).abs().sum(1) /
            b.abs().sum(1).clamp_min(1e-14))


def margins(g,sol):
    cap=g.capillary_mask & g.edge_mask
    return ((sol["Q"].abs()-g.q_min_capillary) /
            g.q_min_capillary.clamp_min(.1)).masked_fill(~cap,0.)


def pressure(g,sol):
    cap=g.edge_mask & g.capillary_mask
    short=(g.q_min_capillary-sol["Q"].abs()-TOL).relu()
    r=(short/g.q_min_capillary.clamp_min(.1)).masked_fill(~cap,0.)
    return torch.log1p(r.amax(1))


def cross(initial,ds,ns):
    p=initial["dissipation"]
    gd=ds["G"]
    assert (p>0).all() and torch.equal(gd,ns["G"])
    d,n=ds["dP"],ns["dP"]
    a=ds["dissipation"]/p
    b=ns["dissipation"]/p
    work=(d*gd*n).sum(-1)/p
    norm=((d-n).square()*gd).sum(-1)/p
    return torch.stack((work-1,a+b-2-norm,a*b-1),1)


def check_identity(sol,other):
    errors={}
    for k in ("P","Q","dP","dissipation"):
        torch.testing.assert_close(other[k],sol[k],rtol=2e-10,atol=2e-9)
        errors[k]=float((other[k]-sol[k]).abs().max())
    return errors


def observe(m,g,x,sol,h=None):
    # The same GNN layer is called on nominal and inactive fault slots, in that order.
    stash={}
    def hook(label):
        def grab(module,inputs,out):
            edge=out[0] if isinstance(out,tuple) else out
            stash.setdefault(label,edge.detach())
        return grab
    handles=[obj.register_forward_hook(hook(name)) for name,obj in
             (("l1",m.layers[0]),("l2",m.layers[1]),("broadcast",m.summary),("source",m.service_paths))]
    try:
        action,hidden=m.decide(g,topology(g),g.coordinates(),x,sol,h)
    finally:
        for handle in handles:
            handle.remove()
    stash.update(score=action,h=hidden,y=project(x,action,g.coordinates()))
    return stash


def identity_t0(g,s):
    assert s["cap_feasible"].all()
    cap=g.capillary_mask & g.edge_mask
    margin=margins(g,s)
    assert (margin[cap]>.02).all()
    return service_features(margin,cap)


def gate(device):
    torch.set_num_threads(1)
    stamp=signature()
    g=data().slice(slice(0,8)).to(device)
    x=old.start(g)
    co=g.coordinates()
    m=model(0,device=device)
    start=state(m.state_dict())
    with meter() as ledger, torch.no_grad():
        init=solve(g,co,x)
        identity_t0(g,init)
        obs=observe(m,g,x,init)
        assert not obs["source"].any()
        co.require_feasible(obs["y"])
        ctrl=m.decide(g,topology(g),co,x,init,None)
        assert torch.equal(obs["score"],ctrl[0]) and torch.equal(obs["h"],ctrl[1])
        d=solve(g,co,obs["y"])
        checks=[]
        for anchor in range(4):
            n=flow_boundary(g,init,anchor)
            ns=solve(n,co,x)
            diff=check_identity(init,ns)
            assert torch.equal(identity_t0(g,init),identity_t0(n,init))
            assert (chi(n,ns)>0).all() and not chi(g,init).any()
            incoming=observe(m,n,x,init)
            assert torch.equal(obs["broadcast"],incoming["broadcast"])
            assert (obs["score"]-incoming["score"]).abs().max()>1e-10
            end=solve(n,co,obs["y"])
            err=cross(init,d,end)
            assert err[:,:2].abs().max()<1.e-8 and err[:,2].min()>-1e-8
            bad=replace(n,node_inflow=n.node_inflow*1.1)
            fail=cross(init,d,solve(bad,co,obs["y"]))
            assert (fail[:,0].abs()>.09).all()
            checks.append(dict(anchor=anchor,errors=diff,max_cross=float(err[:,:2].abs().max())))
        # Failure of a non-target edge cannot enter the service term.
        fake={"Q":torch.zeros_like(x)}
        off=replace(g,capillary_mask=torch.zeros_like(g.capillary_mask))
        assert not pressure(off,fake).any()
        qmin=g.q_min_capillary
        for gap in (.5*TOL,2*TOL):
            val=pressure(g,{"Q":qmin-gap})
            assert (val>0).all() if gap>TOL else not val.any()
    # Test differentiability through the actual proposal and linear equilibrium.
    with meter() as vjp_ledger:
        tight=replace(g,q_min_capillary=g.q_min_capillary*2.0)
        action=obs["score"].clone().requires_grad_(True)
        direction=torch.sin(torch.arange(action.numel(),dtype=torch.double)).reshape_as(action).to(action)*g.edge_mask
        def values(u):
            sol=solve(tight,co,project(x,u,co))
            return torch.stack((pressure(tight,sol).mean(),sol["dissipation"].log().mean()))
        base=values(action)
        deriv=[]
        with torch.no_grad():
            fd=(values(action+1e-6*direction)-values(action-1e-6*direction))/2e-6
        for term in base:
            v,=torch.autograd.grad(term,action,retain_graph=True)
            assert torch.isfinite(v).all() and v.norm()>0
            deriv.append((v*direction).sum())
        torch.testing.assert_close(torch.stack(deriv),fd,atol=5e-6,rtol=2e-5)
    assert state(m.state_dict())==start and all(p.grad is None for p in m.parameters())
    save(ROOT/f"check_{device}.json",dict(signature=stamp,device=device,checks=checks,
        deriv=[float(z) for z in deriv],fd=fd.tolist(),forward=ledger,vjp=vjp_ledger,
        torch=str(torch.__version__),state=start,scores=obs["score"].tolist()))
    print("PASS",device,ledger,vjp_ledger,fd.tolist())


def gates():
    cpu,gpu=(read(ROOT/f"check_{device}.json") for device in ("cpu","cuda"))
    assert cpu["state"]==gpu["state"] and cpu["signature"]==gpu["signature"]==signature()
    torch.testing.assert_close(torch.tensor(cpu["scores"],dtype=torch.double),
                               torch.tensor(gpu["scores"],dtype=torch.double),atol=1e-9,rtol=1e-8)
    torch.testing.assert_close(torch.tensor(cpu["deriv"],dtype=torch.double),
                               torch.tensor(gpu["deriv"],dtype=torch.double),atol=1e-8,rtol=1e-7)
    return cpu["signature"]


if __name__=="__main__":
    if sys.argv[1]=="verify":
        gates()
        print("frozen inputs and gates verified")
    else:
        gate(sys.argv[1])

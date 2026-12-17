"""Extra U16 gates: physical orientation, padding, repair curvature and paid trial prefixes."""
from copy import copy, deepcopy
import json
from pathlib import Path

import torch
from torch.nn.functional import pad

from experiments.baselines.external_admission import (select, member, TASKS, AUTHOR, load_author_solver,
                                                        case, DesignGraph, Predictor, CDU, repair, update)
from experiments.baselines.external_graph import Repair
from src.determinism import sha256_file


def reverse(kind, sample):
    other = deepcopy(sample)
    data = other["inputs"]
    if kind=="heat":
        net = data["network"]
        net["edges"] = tuple((b,a) for a,b in net["edges"])
    else:
        q = data["topology"] if kind in ("paired","elec") else data["batch"]
        q["edge_index"] = q["edge_index"].flip(1)
    return other


def padded(g):
    extra = copy(g)
    for key in ("edges","constraint","threshold","valid"):
        setattr(extra,key,pad(getattr(g,key),(0,3)))
    extra.static = pad(g.static,(0,0,0,3),value=123.)
    extra.shift = pad(g.shift,(0,3,0,3))
    return extra


@torch.no_grad()
def invariance(g,mirror):
    torch.manual_seed(0)
    p = Predictor(g.static.size(-1)).double()
    torch.testing.assert_close(g.static,mirror.static,atol=1.e-8,rtol=1.e-8)
    z = p(g)
    torch.testing.assert_close(z,p(mirror),rtol=1.e-8,atol=1.e-8)
    torch.testing.assert_close(z,p(padded(g))[:,:-3])
    if g.constraint.any():
        net = CDU(g.static.size(-1)).double()
        lam = g.random_multiplier()
        extra = padded(g)
        pred = net.propose(g,lam)[-1]
        torch.testing.assert_close(pred,net.propose(extra,pad(lam,(0,3)))[-1][:,:-3])
        a,b = net(g,lam),net(mirror,lam)
        for (y,l,r),(w,t,d) in zip(a,b,strict=True):
            torch.testing.assert_close(y,w,rtol=1.e-8,atol=1.e-8)
            torch.testing.assert_close(r.violation,d.violation,rtol=1.e-8,atol=1.e-8)
            torch.testing.assert_close(t,l,rtol=1.e-8,atol=1.e-8)
    return float((p(g)-p(mirror)).abs().max())


def curvature(g):
    problem = Repair(g,True)
    z = g.log0.detach().clone().requires_grad_(True)
    direction = torch.cos(torch.arange(z.size(1),dtype=z.dtype))[None]*g.ds.top.edge_mask
    def gradient(y,create):
        penalty = problem.ineq_resid(None,y).square().sum()
        return torch.autograd.grad(penalty,y,create_graph=create)[0]
    derivative = gradient(z,True)
    hv, = torch.autograd.grad((derivative*direction).sum(),z)
    eps = 1.e-5
    fd = (gradient(z+eps*direction,False)-gradient(z-eps*direction,False))/(2*eps)
    error = float((hv-fd).abs().max()/(1+fd.abs().max()))
    assert error<1.e-4 and hv.norm()>0.,error
    return error


def prefixes(ds,task):
    torch.manual_seed(0)
    author = load_author_solver(AUTHOR)
    g = DesignGraph(ds,task)
    p = Predictor(g.static.size(-1)).double()
    opt = torch.optim.Adam(p.parameters(),lr=.0005)
    z,reg,_ = repair(g,p(g),author,training=True)
    update(g.measure(z).cost.mean()+reg,p.parameters(),opt)
    fresh = DesignGraph(ds,task)
    out,_,trace = repair(fresh,p(fresh).detach(),author,training=False)
    assert fresh.bills==1+len(trace.trials)
    points = [ds.initial,*trace.trials]
    gap,cost,ok,win = [],[],[],[]
    with torch.no_grad():
        for x in points:
            obs = ds.observe(x,reference=False)
            c,m,s = task.score(obs,fresh.origin)
            obj = obs.equilibrium.service
            gap.append(float((-obj.margin(obs.equilibrium.state)*obj.scale).clamp_min(0.).max()))
            cost.append(float(c[0]))
            ok.append(bool(m>=0))
            win.append(bool(s))
    torch.testing.assert_close(points[-1],fresh.shares(out))
    return dict(calls=len(points),gap=gap,ok=ok,cost=cost,win=win,
                first_safe=next((i+1 for i,v in enumerate(ok) if v),None),
                first_win=next((i+1 for i,v in enumerate(win) if v),None),
                safe_by_16=any(ok[:16]),min_gap_16=min(gap[:16]),
                unique_materials=len({x.numpy().tobytes() for x in points}))


def main(path):
    torch.set_num_threads(1)
    choices = select()
    raw = torch.load(TASKS/"public/tasks.pt",weights_only=True,map_location="cpu")
    reports = []
    for row in choices:
        name,block,i = row["case"].split("/")
        full = raw[name]["blocks"][block]
        one = member(full,int(i),len(full["initial"]))
        ds,task = case(row["kind"],block,one)
        other = case(row["kind"],block,reverse(row["kind"],one))
        g = DesignGraph(ds,task)
        err = invariance(g,DesignGraph(*other))
        values = dict(case=row["case"],orientation=err)
        if not int(row["feasible0"]):
            values["curvature"] = curvature(g)
            values["prefix"] = prefixes(ds,task)
        reports.append(values)
        print(row["case"],err,values.get("curvature"),values.get("prefix",{}).get("first_safe"),flush=True)
    with path.open("x") as f:
        json.dump(dict(code=sha256_file(Path(__file__)),reports=reports),f,allow_nan=False)


if __name__=="__main__":
    main(Path("extra.json"))

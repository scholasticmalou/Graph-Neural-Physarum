"""Offline existence witnesses at the first service boundary crossed after recovery."""
from pathlib import Path
import json
import math
import sys

import torch
import evaluate_competition as e
from src.hanoi_hydraulics import solve_hazen_williams


a=e.a
TV=1e-4
EPS=1e-8


def physics(g,c,x):
    state=solve_hazen_williams(c.to_native(x),g)
    slack=state["H"]-g.effective_h_min()[:,None]
    margin=slack.masked_fill(~state["user_mask"][:,None],torch.inf).amin((1,2))
    return margin,state["mean_diss_kw"]


def batch_physics(g,x):
    bg=g.slice(torch.zeros(len(x),dtype=torch.long))
    c=a.ADAPTER.coordinates(bg)
    c.require_feasible(x)
    return physics(bg,c,x)


@torch.no_grad()
def ranked_witness(g,c,x,logits,dm,de,amount):
    # A monotone score remap can send proportional mass to a prefix and
    # withdraw it from a disjoint suffix, skipping bound-ineligible edges.
    scores=logits[0]
    levels=scores[c.edge_mask[0]].unique().sort(descending=True).values
    take=(scores[None,:]>=levels[:,None]) & (x<c.upper)
    give=(scores[None,:]<=levels[:,None]) & (x>c.lower)
    take_mass=x*take
    give_mass=x*give
    u,v=take_mass.sum(1),give_mass.sum(1)
    i,j=((levels[:,None]>levels[None,:]) & (u[:,None]>0) & (v[None,:]>0)).nonzero(as_tuple=True)
    assert len(i)
    dirs=take_mass[i]/u[i,None]-give_mass[j]/v[j,None]
    pressure=dirs@dm[0]
    energy=dirs@de[0]
    scores_safe=(pressure>1e-8)&(energy< -1e-8)
    bounded=((x+amount*dirs<=c.upper)&(x+amount*dirs>=c.lower)).all(1)
    eligible=(scores_safe&bounded).nonzero().flatten()
    best=None
    if len(eligible):
        picked=eligible[energy[eligible].argsort()[:24]]
        trials=x+amount*dirs[picked]
        margin,cost=batch_physics(g,trials)
        here=physics(g,c,x)[1]
        valid=(margin>=-e.TOL)&(cost<here*(1-EPS))
        if valid.any():
            s=int(valid.nonzero()[0,0])
            k=int(picked[s])
            remap=torch.zeros_like(x)
            remap[0,scores>=levels[i[k]]]=torch.log1p(amount/u[i[k]])
            remap[0,scores<=levels[j[k]]]=torch.log1p(-amount/v[j[k]])
            check=a.propose(x,remap,c)
            torch.testing.assert_close(check,trials[s:s+1],rtol=1e-8,atol=1e-11)
            m,energy_new=physics(g,c,check)
            assert m>=-e.TOL and energy_new<here*(1-EPS)
            best=dict(buy_count=int(take[i[k]].sum()),sell_count=int(give[j[k]].sum()),
                      margin=float(m),saving=float(1-energy_new/here))
    return dict(n=len(i),max_slope=float(pressure.max()),positive=int((pressure>1e-8).sum()),
                simultaneous=int(scores_safe.sum()),bounded=len(eligible),verified=best)


@torch.enable_grad()
def alternatives(g,c,x,amount):
    # Rank all ordered pairs by dissipation slope; screen against the binding user.
    # Only candidates passing a full nonlinear forward solve count as witnesses.
    z=x.detach().requires_grad_()
    margin,diss=physics(g,c,z)
    slope,=torch.autograd.grad(margin.sum(),z,retain_graph=True)
    cost,=torch.autograd.grad(diss.sum(),z)
    give=((x-c.lower)>=amount)[0]
    take=((c.upper-x)>=amount)[0]
    i,j=(give[:,None]&take[None,:]).nonzero(as_tuple=True)
    gain=cost[0,i]-cost[0,j]
    valid=(i!=j)&(gain>0)&(slope[0,j]>=slope[0,i])
    idx=valid.nonzero().flatten()
    idx=idx[gain[idx].argsort(descending=True)[:24]]
    choices=x.repeat(len(idx),1)
    ar=torch.arange(len(idx))
    choices[ar,i[idx]]-=amount
    choices[ar,j[idx]]+=amount
    return choices,i[idx],j[idx]


@torch.enable_grad()
def tangent(g,c,x,a0,trial):
    """Right derivative of a box-softmax ray, including one-sided contacts."""
    valid=c.edge_mask & (c.lower<c.upper)
    lo,hi=a0[valid].min(),a0[valid].max()
    def velocity(price):
        v=x*(a0-price)
        v=torch.where(x<=c.lower,v.clamp_min(0),v)
        v=torch.where(x>=c.upper,v.clamp_max(0),v)
        return v.masked_fill(~valid,0.)
    for _ in range(60):
        mid=.5*(lo+hi)
        if velocity(mid).sum()>0:
            lo=mid
        else:
            hi=mid
    v=velocity(.5*(lo+hi))
    assert v.sum().abs()<1e-11
    var=x.clone().requires_grad_()
    m,energy=physics(g,c,var)
    dm,=torch.autograd.grad(m.sum(),var,retain_graph=True)
    de,=torch.autograd.grad(energy.sum(),var)
    predicted=float((dm*v).sum())
    with torch.no_grad():
        dt=1e-5
        dx=a.propose(x,a0*dt,c)
        factual=float((physics(g,c,dx)[0]-m)/dt)
    order=ranked_witness(g,c,x,a0,dm,de,float(a.tv(x,trial)))
    return dict(slope=predicted,finite=factual,energy_slope=float((de*v).sum()),order=order,
                slope_per_tv=predicted/max(1e-16,float(v.abs().sum())*.5),
                exchange_slope=float((dm*(trial-x)).sum()),exchange_energy=float((de*(trial-x)).sum()))


@torch.no_grad()
def investigate(g,start,old,x,y,model):
    c=a.ADAPTER.coordinates(g)
    top=a.prepare_topology(g)
    policy=model.bind_graph(g,top)
    m0,c0=physics(g,c,x)
    m1,c1=physics(g,c,y)
    assert m0>=-e.TOL and m1< -e.TOL
    # Locate one crossing in the segment, without assuming a monotonic head.
    low,high=0.,1.
    for _ in range(32):
        mid=(low+high)*.5
        if physics(g,c,x+mid*(y-x))[0]>=-e.TOL:
            low=mid
        else:
            high=mid
    z=x+low*(y-x)
    margin,cost=physics(g,c,z)
    assert -e.TOL<=margin.item()<=-e.TOL+2e-6
    # At the next step, only material changes; memory is the actual last write.
    logits,_=policy(a.fields(g,c,top,z),top,old,c,z,start)
    proposal=a.propose(z,logits,c)
    amount=min(TV,float(a.tv(z,proposal)))
    assert amount>1e-9
    ray=z+(proposal-z)*amount/a.tv(z,proposal)
    left,right=0.,1.
    for _ in range(30):
        middle=(left+right)*.5
        if a.tv(z,a.propose(z,logits*middle,c))<amount:
            left=middle
        else:
            right=middle
    scaled=a.propose(z,logits*((left+right)*.5),c)
    tiny=a.propose(z,logits*1e-4,c)
    choices,donors,receivers=alternatives(g,c,z,amount)
    packed=torch.cat((proposal,tiny,ray,scaled,choices))
    actual_tv=a.tv(z,packed)
    assert (actual_tv[2:]-amount).abs().max()<1e-9
    margins,energy=batch_physics(g,packed)
    safe=margins>=-e.TOL
    improvement=(cost-energy)/cost
    success=safe & (improvement>EPS)
    witness=(success[4:]).nonzero().flatten()
    best=None
    if len(witness):
        k=int(witness[improvement[4:][witness].argmax()])
        best=dict(donor=int(donors[k]),receiver=int(receivers[k]),
                  improvement=float(improvement[k+4]),margin=float(margins[k+4]))
        best["tangent"]=tangent(g,c,z,logits,choices[k:k+1])
    def result(i):
        return dict(safe=bool(safe[i]),useful=bool(success[i]),margin=float(margins[i]),
                    tv=float(actual_tv[i]),improvement=float(improvement[i]))
    return dict(fraction=low,pre_margin=float(m0),pre_cost=float(c0),raw_cost=float(c1),
                at_margin=float(margin),at_cost=float(cost),budget=amount,
                pre_to_boundary_better=bool(cost<c0*(1-EPS)),
                normal=result(0),tiny=result(1),straight=result(2),scaled=result(3),
                candidates=len(choices),witness=best)


@torch.no_grad()
def run(shard):
    torch.set_num_threads(1)
    a.enable_strict_determinism(0)
    models=e.lock()
    saved=e.read(Path(f"eval/{shard}.json"))
    records=e.read(Path(f"audit/{shard}.json"))
    assert e.fingerprint(models)==saved["weights"]
    old,g,x0,x,_=e.inputs(saved["split"],saved["head"],saved["j"],True)["wide"]
    c=a.ADAPTER.coordinates(g)
    top=a.prepare_topology(g)
    rows=[]
    for s in (0,1):
        m=models[f"path{s}"]
        policy=m.bind_graph(g,top)
        h=a.prefix(m,old,x0,x,c,top)
        state=x
        for t in range(1,16):
            action,h=policy(a.fields(g,c,top,state),top,h,c,state,x)
            target=a.propose(state,action,c)
            for row in records:
                if row["seed"]!=s or row.get("crossing")!=t:
                    continue
                j=row["i"]-saved["j"]
                sl=slice(j,j+1)
                res=investigate(g.slice(sl),x[sl],h[sl],state[sl],target[sl],m)
                assert math.isclose(res["pre_margin"],row["pre"],rel_tol=1e-6,abs_tol=1e-7)
                rows.append(dict(row,**res))
            state=target
    assert len(rows)==sum("crossing" in r for r in records)
    assert e.fingerprint(models)==saved["weights"]
    Path(f"ordered/{shard}.json").write_text(json.dumps(rows,allow_nan=False))
    print("verified",shard,len(rows))


def summarize():
    rows=sum([e.read(Path(f"ordered/{i}.json")) for i in range(10)],[])
    assert len(rows)==53 and len({(r["head"],r["split"],r["i"],r["seed"]) for r in rows})==53
    results={}
    for k,part in (("relost",[r for r in rows if r["relost"]]),("recovered",[r for r in rows if r["ok"]])):
        out=dict(n=len(part),boundary_improved=sum(r["pre_to_boundary_better"] for r in part))
        for key in ("normal","tiny","straight","scaled"):
            out[key]=dict(safe=sum(r[key]["safe"] for r in part),useful=sum(r[key]["useful"] for r in part))
        out.update(witness=sum(r["witness"] is not None for r in part),
                   alternative_only=sum(r["witness"] is not None and not r["scaled"]["useful"] for r in part))
        diag=[r["witness"]["tangent"] for r in part if r["witness"]]
        out.update(outward=sum(t["slope"]<0 for t in diag),
                   confirmed=sum(t["slope"]<0 and t["finite"]<0 for t in diag),
                   opposite=sum(t["slope"]<0 and t["finite"]<0 and t["exchange_slope"]>0
                                and t["exchange_energy"]<0 for t in diag))
        outward=[t["order"] for t in diag if t["slope"]<0]
        out.update(ordered_positive=sum(v["positive"]>0 for v in outward),
                   ordered_simultaneous=sum(v["simultaneous"]>0 for v in outward),
                   ordered_verified=sum(v["verified"] is not None for v in outward))
        results[k]=out
    print(results)
    Path("GENFP_COMPETITION_FRONTIER_2026-12-12.json").write_text(
        json.dumps(dict(groups=results,rows=rows),allow_nan=False,indent=2))


if __name__=="__main__":
    summarize() if sys.argv[1]=="summary" else run(int(sys.argv[1]))

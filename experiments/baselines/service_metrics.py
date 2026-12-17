"""U15-C2:C4. Score paid physical states independently from the recorded choices."""
import numpy as np
import torch

from experiments.unification.budget_delivery import select
from src.genfp import Goal
from src.box_softmax import box_softmax

CUTS = (2,4,6,8,11,16)


def extra_reference(kind, ds):
    return kind == "heat" or (kind=="water" and ds.empty is not None)


def numerical(ds, task, length, bt):
    """U11 mirror steps in released adapter coordinates, including failed BT trials."""
    y = ds.initial
    eta = y.new_full((len(y),1),.25)
    trials, takes, costs = [], [], []
    columns = 0
    for t in range(length):
        ds.chart.require_feasible(y)
        obs = ds.observe(y,reference=False)
        if not t:
            initial = obs
        cost, margin, _ = task.score(obs,initial)
        eq = obs.equilibrium
        field, obj, r = eq.state, eq.service, eq.response
        gap = obj.margin(field,True).clamp_max(0.)
        debt = .5*gap.square().sum(1)
        take = torch.ones_like(cost,dtype=torch.bool)
        if t and bt:
            take = (debt<prev_debt) | ((debt==prev_debt) & (cost<prev_cost))
        trials.append(y)
        takes.append(take)
        costs.append(cost)
        if t == length-1:
            break
        q, dp = field.q,r.drop(field.p)
        if task.goal == Goal.TEMPERATURE:
            node,edge = eq.cost_weights,torch.zeros_like(q)
        else:
            assert task.goal==Goal.POWER
            scale = 1./(q*dp).sum(1,True).clamp_min(1.e-20)
            node,edge = r.net(scale*q),scale*dp
        bad = margin[:,None]<0.
        g = gap*obj.direction/obj.scale
        if obj.edge:
            node,edge = node.masked_fill(bad,0.),torch.where(bad,g*q.sign(),edge)
        else:
            node,edge = torch.where(bad,g,node),edge.masked_fill(bad,0.)
        grad = r.transpose(edge,node)*r.pulse(torch.ones_like(y))
        assert grad.isfinite().all()
        columns += r.calls["transpose"]
        if t:
            eta = torch.where(take[:,None],2*eta,eta/2).clamp_max(.25)
            x = torch.where(take[:,None],y,x)
            dx = torch.where(take[:,None],grad,dx)
            prev_cost = torch.where(take,cost,prev_cost)
            prev_debt = torch.where(take,debt,prev_debt)
        else:
            x,dx,prev_cost,prev_debt = y,grad,cost,debt
        logits = x.clamp_min(1.e-15).log()-eta*dx/dx.abs().amax(1,True).clamp_min(1.e-12)
        y = box_softmax(logits.masked_fill(~ds.chart.edge_mask,0.),ds.chart)
    assert columns==(length-1)*len(y)
    return torch.stack(trials),torch.stack(takes),torch.stack(costs),dict(
        loaded=len(y)*length, gradient=columns, transpose=columns, forward=0,
        reference_columns=0, reference_solves=0)


def replay(ds, task, x, take, expected, ok=None):
    if not torch.equal(x[0],ds.initial) or take.dtype!=torch.bool or not take[0].all():
        raise ValueError("Incorrect start or acceptance flag")
    if take.shape!=x.shape[:2] or len(x) not in (16,31):
        raise ValueError("Invalid budget")
    rows = []
    prev = x[0]
    travel = x.new_zeros(len(prev))
    for t, y in enumerate(x):
        ds.chart.require_feasible(y)
        obs = ds.observe(y,reference=False)
        eq = obs.equilibrium
        field,obj = eq.state,eq.service
        if t==0:
            start = obs
        cost,margin,success = task.score(obs,start)
        # Raw physical shortfall, without dividing by the policy's observation scale.
        actual = field.q.abs() if obj.edge else field.p
        gap = (obj.direction*(obj.limit-actual)).clamp_min(0.).masked_fill(~obj.mask,0.)
        violation = gap > obj.tolerance
        assert torch.equal(~violation.any(1),margin>=0)
        travel = travel+.5*take[t]*(y-prev).abs().sum(-1)
        prev = torch.where(take[t,:,None],y,prev)
        row = dict(cost=cost, ok=margin>=0, success=success, gap=gap.amax(1), count=violation.sum(1),
                   objects=obj.mask.sum(1), net=.5*(y-x[0]).abs().sum(-1), travel=travel,
                   worst=gap.argmax(1).masked_fill(margin>=0,-1), accepted=take[t])
        if task.goal==Goal.TEMPERATURE:
            sensor = obj.mask & (obj.limit==305.)
            assert sensor.sum()==len(y)
            row.update(sensor=(gap.masked_fill(~sensor,0.)>obj.tolerance).any(1),
                       sensor_temp=actual.masked_fill(~sensor,0.).sum(1),
                       other=(gap.masked_fill(sensor,0.)>obj.tolerance).any(1))
        rows.append(row)
    a = {k:torch.stack([v[k] for v in rows]) for k in rows[0]}
    torch.testing.assert_close(a["cost"],expected,atol=1.e-8,rtol=1.e-8)
    if ok is not None:
        assert torch.equal(a["ok"],ok)
    assert all(v.isfinite().all() for v in a.values())
    return {k:v.numpy() for k,v in a.items()}


def score(meta, method, states, has_reference):
    take, valid, cost = (states[k] for k in ("accepted","ok","cost"))
    last,best,first,loss = select(cost,valid,take)
    accepted = {k:np.take_along_axis(v,last,axis=0) for k,v in states.items()}
    nn = method.startswith("shared")
    assert len(cost)==(31 if has_reference and not nn else 16)
    for label,t in [*((str(cut),cut-1) for cut in CUTS),
                    ("full",len(cost)-1)]:
        for i,case in enumerate(meta):
            had = first[t,i]>=0
            timeline = accepted["ok"][:t+1,i]
            initial = bool(valid[0,i])
            keep = bool(had and loss[t,i]==0)
            first_at = int(first[t,i]) if had else None
            record = dict(case,method=method,cut=label,loaded=t+1,
                          complete=t+1+(min(t+1,15) if nn and has_reference else 0),
                          objects=int(states["objects"][0,i]),initial_ok=initial,cost0=cost[0,i],
                          gap0=states["gap"][0,i],n0=int(states["count"][0,i]),
                          reached=bool(had),first=first_at,held=keep,relapsed=bool(had and not keep),
                          losses=int(loss[t,i]),failed_steps=int((~timeline[1:]).sum()),
                          gap_sum=accepted["gap"][1:t+1,i].sum(),rejected=int((~take[:t+1,i]).sum()),
                          travel=states["travel"][t,i])
            if "sensor" in states:
                old = accepted["sensor"][:t+1,i]
                other = accepted["other"][:t+1,i]
                record.update(sensor0=bool(old[0]),other0=bool(other[0]),
                              cooled_but_lost=bool(((np.diff(accepted["cost"][:t+1,i]) < -1.e-6)
                                               & timeline[:-1] & ~timeline[1:]).any()))
            for rule,table in (("last",last),("best",best)):
                k = int(table[t,i])
                fields = {key:states[key][k,i].item() if k>=0 else None
                          for key in ("cost","count","gap","net","worst","sensor","sensor_temp","other")
                          if key in states}
                yield dict(**record,selection=rule,at=k if k>=0 else None,ok=bool(k>=0 and valid[k,i]),
                           win=bool(k>=0 and states["success"][k,i]),**fields)

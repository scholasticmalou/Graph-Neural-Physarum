"""Evaluate the sealed D2 incidents without training or future-event information."""

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path

import torch

from genfp_water_d2 import (ADAPTER, CALLS, CAP, ROOT, STEPS, TOL, cap, damaged, load_graphs,
                            pack, tv, verify_damage)
from benchmark_np_water_anchors import water_score
from run_neural_physarum_v2 import _write_json
from src.box_softmax import box_softmax
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file, sha256_tensors
from src.genfp_rollout import run_genfp
from src.hanoi_hydraulics import reduce_nominal_hydraulic_metrics, track_gga_calls
from src.material_update import material_mirror_step
from src.physical_observables import _contrast, _relative_contrast, observe, prepare_topology
from src.transport_feedback import HydraulicTransportFeedback
from train_genfp_water_w1_dual import archived_model, W1_HASHES


@dataclass(frozen=True)
class LockedAdapter(HydraulicTransportFeedback):
    chart: object = None

    def coordinates(self, batch):
        return self.chart


class UnitMeter:
    def __init__(self, chart, locked):
        self.adapter = LockedAdapter(**vars(ADAPTER),chart=chart)
        self.coordinates = self.adapter.coordinates
        self.locked = locked
        self.used = 0
        self.cached = None
        self.left = CAP

    def candidate(self, chart, x, g, **kw):
        proposal = material_mirror_step(chart,x,g,**kw)
        return replace(proposal, shares=cap(x,proposal.shares,self.left) if self.used < CALLS else x)

    def evaluate_for_update(self,x,g,*,material_atol):
        if self.cached and torch.equal(self.cached[0],x):
            return self.cached[1]
        assert self.used < CALLS
        self.used += 1
        f = self.adapter.evaluate(x,g,material_atol=material_atol)
        # A locked coordinate has zero displacement. Exclude its arbitrary derivative
        # from Unit's initial span without changing any movable marginal benefit.
        b = f.share_benefit
        movable = g.edge_mask & ~self.locked
        return replace(f, share_benefit=torch.where(self.locked,b[movable].mean(),b))


def unit(g,old,f):
    chart,live,_,fixed = damaged(g,old,torch.tensor([f]))
    meter = UnitMeter(chart,fixed)
    with track_gga_calls() as calls:
        x = old
        feedback = meter.evaluate_for_update(x,live,material_atol=1e-10)
        path = [dict(pack(feedback.scores),cost=1,move=0.)]
        for _ in range(STEPS):
            if meter.used >= CALLS or meter.left < 1e-12:
                break
            meter.cached = (x,feedback)
            trial = run_genfp(meter,live,x,steps=1,service_tol_m=TOL,candidate_solver=meter.candidate)
            if trial.trace[0].failures:
                raise ValueError("Failed Unit trial requires explicit solver audit")
            if trial.trace[0].status != "accepted":
                break
            y,feedback = trial.last.shares,trial.last.feedback
            assert torch.equal(old[fixed],y[fixed])
            move = float(tv(x,y))
            meter.left -= move
            x = y
            path.append(dict(pack(feedback.scores),cost=meter.used,move=move))
    assert calls.total_calls == calls.nominal_calls == meter.used <= CALLS and meter.left >= -1e-12
    return dict(path=path,used=meter.used,net=float(tv(old,x)),terminal=x[0].tolist())


def fields(g,chart,top,x,*,sink=None):
    return observe(x,chart,g,top,perturb=True,encoding="bounded",pressure="tangent",
                   keep_hydraulic_pair=True,hydraulic_sink=sink)


def propose(x,action,chart):
    return box_softmax(torch.where(chart.edge_mask,x,1.).log()+action,chart)


def history_state(model,g,history):
    chart,top = ADAPTER.coordinates(g),prepare_topology(g)
    bound = model.bind_graph(g,top)
    hidden = None
    for s in history[:-1]:
        x=s[None]
        _,hidden=bound(fields(g,chart,top,x),top,hidden,chart,x,history[:1])
    if hidden is None or not hidden.count_nonzero():
        raise ValueError("No inherited state")
    return hidden


def material_refresh(obs,x,chart):
    # Keep the first flow and head field. Density = frozen power / LIVE share.
    em = chart.edge_mask
    safe = torch.where(em,x,1.)
    edge = obs.edge.clone()
    q,dh = obs.hydraulic_pair
    edge[...,0] = _contrast(safe*em.sum(-1,keepdim=True),1.)
    edge[...,1] = (x-chart.lower)/(chart.upper-chart.lower).clamp_min(1e-15)
    edge[...,4] = _relative_contrast((q*dh).abs().mean(1)/safe,em)
    return replace(obs,edge=edge.masked_fill(~em[...,None],0.))


def first_contrast(model,g,old,ids,h,first):
    chart,live,_,_ = damaged(g,old,ids)
    intact = g.slice(torch.zeros_like(ids))
    top = prepare_topology(intact)
    bound = model.bind_graph(intact,top)
    action,_ = bound(fields(intact,chart,top,old),top,h,chart,old,old)
    prior = propose(old,action,chart)
    amount = torch.minimum(tv(old,prior),tv(old,first)).clamp_max(CAP)
    paths = [cap(old,p,amount) for p in (prior,first)]
    for p in paths:
        chart.require_feasible(p)
        torch.testing.assert_close(tv(old,p),amount,atol=1e-12,rtol=0.)
    scores = [water_score(p,chart,live,ADAPTER) for p in paths]
    return [dict(amount=float(amount[i]),intact=pack(scores[0],i),live=pack(scores[1],i))
            for i in range(len(ids))]


def neural(model,g,old,ids,inherited,mode):
    freeze = mode=="frozen"
    k=len(ids)
    hidden = None if mode=="reset" else inherited
    x = old.clone()
    remaining = x.new_full((k,),CAP)
    paths = [[] for _ in range(k)]
    first_obs = context = None
    extra = int(bool(model.bind_graph(g,prepare_topology(g)).reads_load_probe))
    # States that reach the relocation cap still get their terminal full-load solve.
    idx = torch.arange(k)
    with track_gga_calls() as calls:
        for step in range(STEPS+1):
            chart,live,_,locked = damaged(g,old[idx],ids[idx])
            top = prepare_topology(live)
            bound = model.bind_graph(live,top)
            state = x[idx]
            chart.require_feasible(state)
            assert torch.equal(state[locked],old[idx][locked])
            if freeze and step:
                scored = water_score(state,chart,live,ADAPTER)
            else:
                solved = []
                obs = fields(live,chart,top,state,sink=solved.append)
                s = solved[0]
                scored = reduce_nominal_hydraulic_metrics(s["H"],s["Q"],s["dH"],live,
                      nom_head_weight=ADAPTER.nom_head_weight,smooth_tau=ADAPTER.smooth_tau)
                if step==0:
                    first_obs = obs
            used = 1+step+extra*(min(1,step) if freeze else step)
            for i,j in enumerate(idx.tolist()):
                paths[j].append(dict(pack(scored,i),cost=used,move=0. if not step else float(last_move[j])))
            active = remaining[idx] > 1e-12
            if step==STEPS or not active.any():
                break
            if not active.all():
                idx=idx[active]
                chart,live,_,locked=damaged(g,old[idx],ids[idx])
                top=prepare_topology(live)
                bound=model.bind_graph(live,top)
                state=x[idx]
                if not freeze:
                    obs=subset(obs,active)
            if freeze and step:
                obs=material_refresh(subset(first_obs,idx),state,chart)
                ctx=context[idx]
            else:
                ctx=model.load_projection(bound.physical_slots(obs,chart,state))
                if not step:
                    context=ctx
            action,h=model(obs,top,None if hidden is None else hidden[idx],bound.base.weight,None,
                           nominal_node_context=bound.base.node_context,nominal_edge_context=ctx)
            if not step:
                hidden=h.clone()
            else:
                hidden[idx]=h
            y=cap(state,propose(state,action,chart),remaining[idx])
            if not step:
                first=y.clone()
            last_move=remaining.new_zeros(k)
            last_move[idx]=tv(state,y)
            remaining-=last_move
            x[idx]=y
    assert calls.n1_calls==0 and calls.total_batch_scenarios==g.num_scenarios*sum(p[-1]["cost"] for p in paths)
    assert all(p[-1]["cost"]<=CALLS for p in paths) and remaining.min()>=-1e-12
    return [dict(path=p,used=p[-1]["cost"],net=float(tv(old,x)[i]),terminal=x[i].tolist())
            for i,p in enumerate(paths)],first


def subset(obs,idx):
    return replace(obs,edge=obs.edge[idx],node=obs.node[idx],nominal_rms=obs.nominal_rms[idx],
                   perturbed_rms=obs.perturbed_rms[idx],hydraulic_pair=tuple(t[idx] for t in obs.hydraulic_pair))


@torch.no_grad()
def run_one(key,g,events,models):
    history=torch.tensor(events["history"],dtype=torch.float64)
    ids=torch.tensor([e["pipe"] for e in events["events"]])
    old=history[-1:].expand(len(ids),-1)
    chart,live,fixed=verify_damage(g,old,ids)
    assert events["graph"]==batch_fingerprint(g)
    rows=[]
    for e in events["events"]:
        frozen_start=dict(e["shock"],cost=1,move=0.)
        rows.append(dict(pipe=e["pipe"],group=e["group"],stay=dict(path=[frozen_start],used=1,net=0.,
                    terminal=old[0].tolist()),unit=unit(g,history[-1:],e["pipe"])))
    for seed,model in enumerate(models):
        initial=history_state(model,g,history).expand(len(ids),-1,-1).clone()
        for mode in ("keep","reset","frozen"):
            values,first=neural(model,g,old,ids,initial.clone(),mode)
            if mode=="keep":
                baseline=first
                contrasts=first_contrast(model,g,old,ids,initial,first)
            if mode=="frozen":
                torch.testing.assert_close(first,baseline,atol=1e-13,rtol=0.)
            for i,r in enumerate(rows):
                r[mode+str(seed)]=values[i]
                if mode=="keep":
                    r["contrast"+str(seed)]=contrasts[i]
    # Independent terminal rerating, outside the adaptation budget.
    for arm in ("unit","keep0","keep1","reset0","reset1","frozen0","frozen1"):
        y=torch.tensor([r[arm]["terminal"] for r in rows],dtype=torch.float64)
        chart.require_feasible(y)
        assert torch.equal(y[fixed],old[fixed])
        score=water_score(y,chart,live,ADAPTER)
        for i,r in enumerate(rows):
            p=r[arm]["path"]
            for name,val in pack(score,i).items():
                assert abs(val-p[-1][name])<1e-7*(1+abs(val)),(arm,name,val,p[-1][name])
                v=r["stay"]["path"][0][name]
                assert abs(p[0][name]-v)<1e-7*(1+abs(v))
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--digest",required=True)
    p.add_argument("--shard",type=int,required=True)
    p.add_argument("--shards",type=int,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    enable_strict_determinism(12)
    if sha256_file(ROOT/"frozen.json")!=args.digest:
        raise ValueError("Event manifest changed")
    hashes=json.loads((ROOT/"frozen.json").read_text())["hashes"]
    assert sha256_file(ROOT/"graphs.pt")==hashes["graphs.pt"]
    graphs=load_graphs()
    models=[archived_model(Path("archived_w1"),"probe",s,"cpu",dual=False) for s in (0,1)]
    weights=[sha256_tensors(m.state_dict()) for m in models]
    for key in list(graphs)[args.shard::args.shards]:
        path=ROOT/"events"/f"{key}.json"
        output=ROOT/"results"/f"{key}.json"
        if output.exists():
            continue
        assert sha256_file(path)==hashes[str(path.relative_to(ROOT))]
        rows=run_one(key,graphs[key],json.loads(path.read_text()),models)
        assert weights==[sha256_tensors(m.state_dict()) for m in models]
        _write_json(output,dict(key=key,events=args.digest,weights=W1_HASHES["probe"],rows=rows))
        print(key,len(rows),flush=True)


if __name__=="__main__":
    main()

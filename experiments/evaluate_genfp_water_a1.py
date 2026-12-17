"""Read-only, nominal-only five-city GenFP evaluation; no training or selection."""

from dataclasses import asdict, replace
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch
import argparse
import json

import torch

from benchmark_np_water_anchors import water_score
from experiments.baselines.fsnet_water import WaterRepair, load_author_solver, predictor_and_repair, water_shares
from run_fsnet_water import (_load_model, case_batch, restore_tangent, SERVICE_TOL_M, FIXED,
                             read_arm, datasets)
from run_neural_physarum_v2 import _write_json
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file, sha256_tensors
from src.genfp_factorized import ConstantGlobalScalePolicy, bind_response
from src.genfp_rollout import run_genfp
from src.hanoi_hydraulics import track_gga_calls
from src.material_update import material_mirror_step
from src.neural_physarum_v2 import rollout, uniform_native_shares
from src.physical_observables import prepare_topology
from src.transport_feedback import HydraulicTransportFeedback
from train_genfp_water_w1_dual import archived_model, W1_HASHES


BASE=Path("baseline")
OLD=Path("old")
OUT=Path("out")
KEYS=("total","nom_obj","nom_diss_kw","nom_max_deficit","nom_min_pressure","nom_head_pen")


def real(name, device):
    graph, original, inp=case_batch(name,device,HydraulicTransportFeedback(),None)
    ref=json.loads((BASE/"case_scores"/f"{name}.json").read_text())
    prior=ref["cases"][name]
    if (batch_fingerprint(graph)!=prior["graph_sha256"] or inp!=prior["source_inp_sha256"]
            or asdict(original)!=prior["adapter"] or graph.batch_size!=1):
        raise ValueError("Incorrect archived graph, bounds or budget")
    return graph,replace(original,lambda_fail=0.),ref


@torch.no_grad()
def trajectory(xs, graph, adapter, label):
    chart=adapter.coordinates(graph)
    path=[]
    with track_gga_calls() as audit:
        for t,x in enumerate(xs):
            chart.require_feasible(x,atol=1e-10)
            score=water_score(x,chart,graph,adapter)
            if not all(torch.isfinite(score[k]).all() for k in KEYS) or not torch.equal(score["total"],score["nom_obj"]):
                raise ValueError("Invalid nominal score")
            path.append(dict(t=t,service=bool(score["nom_max_deficit"]<=SERVICE_TOL_M),
                             material=x[0].tolist(),**{k:float(score[k]) for k in KEYS}))
    assert audit.nominal_calls==len(xs) and not audit.n1_calls
    feasible=[p for p in path if p["service"]]
    best=min(feasible,key=lambda p:p["total"]) if feasible else None
    last=path[-1]
    return {"method":label,"path":path,"last_step":last["t"],
            "first_service":feasible[0]["t"] if feasible else None,
            "best_service":best["t"] if best else None,
            "least_deficit":min(path,key=lambda p:p["nom_max_deficit"])["t"],
            "rebound_pct":100*(last["total"]/best["total"]-1) if best and last["service"] else None,
            "offline_gga":audit.to_dict()}


class AnalyticLog:
    def __init__(self,adapter):
        self.adapter=adapter
        self.coordinates=adapter.coordinates
        self.y={}
        self.trial=0

    def candidate(self,*a,**kw):
        self.trial+=1
        return material_mirror_step(*a,**kw)

    def evaluate_for_update(self,x,g,**kw):
        f=self.adapter.evaluate_for_update(x,g,**kw)
        self.y[self.trial]=x
        return f


@torch.no_grad()
def analytic(graph,adapter,fixed):
    ledger=AnalyticLog(adapter)
    start=uniform_native_shares(adapter.coordinates(graph))
    policy=bind_response(ConstantGlobalScalePolicy(FIXED).to(graph.lengths),graph) if fixed else None
    with track_gga_calls() as calls:
        solved=run_genfp(ledger,graph,start,steps=15,response_policy=policy,service_tol_m=SERVICE_TOL_M,
                         candidate_solver=ledger.candidate)
    xs=[start]
    index=0
    for s in solved.trace:
        index+=s.trials
        if s.status=="accepted":
            xs.append(ledger.y[index])
    assert torch.equal(xs[-1],solved.last.shares) and calls.n1_calls==0 and index==ledger.trial
    row=trajectory(xs,graph,adapter,"fixed" if fixed else "unit")
    row.update(steps=[asdict(s) for s in solved.trace],calls=calls.to_dict())
    return row


def fsnet(model,graph,adapter):
    author=load_author_solver(BASE/"external/fsnet/utils/lbfgs.py")
    original=WaterRepair.ineq_resid
    history=[]
    def record(problem,x,y):
        # Upstream evaluates gradients only at initial and accepted iterates.
        if y.requires_grad and y.is_leaf:
            history.append(y.detach().clone())
        return original(problem,x,y)
    with patch.object(WaterRepair,"ineq_resid",record),track_gga_calls() as calls:
        y0,y1,chart,_=predictor_and_repair(model,graph,adapter,author,train=False)
    assert 1<=len(history)<=51 and torch.equal(y0,history[0]) and torch.equal(y1,history[-1])
    assert not calls.n1_calls
    row=trajectory([water_shares(y,chart) for y in history],graph,adapter,"fsnet")
    row.update(calls=calls.to_dict())
    return row


@torch.no_grad()
def learned(model,graph,adapter,method):
    top=prepare_topology(graph)
    policy=model if method=="np" else model.bind_graph(graph,top,0.)
    with track_gga_calls() as calls:
        path=rollout(policy,adapter.coordinates(graph),graph,topology=top,steps=15)
    assert calls.nominal_calls==15 and not calls.n1_calls
    assert calls.other_calls==15*int(getattr(policy,"reads_load_probe",False))
    row=trajectory(path.shares,graph,adapter,method)
    row.update(calls=calls.to_dict())
    return row


def run(name):
    graph,adapter,ref=real(name,"cpu")
    prior=ref["cases"][name]
    outputs=[]
    for tag in ("probe","zero","np","fsnet","unit","fixed"):
        for seed in ((0,1) if tag not in ("unit","fixed") else (None,)):
            if seed is None:
                row=analytic(graph,adapter,tag=="fixed")
            else:
                if tag=="np":
                    meta=read_arm(OLD,"tangent",seed,35)
                    digest=ref["np_checkpoint_hashes"][seed]
                    assert meta["checkpoint_sha256"]==digest
                    model=restore_tangent(OLD/f"tangent{seed}/best_e35.pt",meta,"cpu")
                elif tag=="fsnet":
                    model,_,meta=_load_model(BASE/"fit_final",seed,"cpu")
                    digest=ref["fsnet_runs"][str(seed)]["weights_sha256"]
                    assert digest==meta["weights_sha256"]
                else:
                    model=archived_model(Path("archived_w1"),tag,seed,"cpu",dual=False)
                    digest=W1_HASHES[tag][seed]
                before=sha256_tensors(model.state_dict())
                row=fsnet(model,graph,adapter) if tag=="fsnet" else learned(model,graph,adapter,tag)
                assert sha256_tensors(model.state_dict())==before
                row["weights"]=digest
            row["seed"]=seed
            if tag in prior["rows"]:
                raw=prior["rows"][tag]
                old=raw[0] if seed is None else raw[seed][0]
                if seed is not None or prior["adapter"]["lambda_fail"]==0:
                    torch.testing.assert_close(torch.tensor(row["path"][-1]["material"],dtype=torch.float64),
                        torch.tensor(old["material"],dtype=torch.float64),atol=1e-10,rtol=1e-8)
                    row["matches_archived_material"]=True
            outputs.append(row)
            final=row["path"][-1]
            print(name,tag,seed,row["last_step"],final["total"],final["nom_max_deficit"],flush=True)
    data={"name":name,"graph_sha256":batch_fingerprint(graph),"inp":prior["source_inp_sha256"],
          "adapter":asdict(adapter),"edges":int(graph.edge_mask.sum()),"nodes":int(graph.node_mask.sum()),
          "heads":graph.effective_res_heads()[graph.effective_res_mask()].tolist(),
          "scenarios":graph.num_scenarios,"budget":float(graph.budget),"tol_m":SERVICE_TOL_M,"runs":outputs}
    _write_json(OUT/f"{name}.json",data)


@torch.no_grad()
def clock(device):
    graph,adapter,_=real("balerma",device)
    chart=adapter.coordinates(graph)
    top=prepare_topology(graph)
    results=[]
    def sync():
        if device=="cuda":
            torch.cuda.synchronize()
    for seed in (0,1):
        model=archived_model(Path("archived_w1"),"probe",seed,device,dual=False)
        policy=model.bind_graph(graph,top,0.)
        assert graph.num_edges==454 and policy.reads_load_probe
        for steps in (1,15):
            run=lambda:rollout(policy,chart,graph,steps=steps,topology=top)
            baseline=run()
            samples=[]
            for _ in range(5):
                with track_gga_calls() as calls:
                    sync()
                    start=perf_counter()
                    traced=run()
                    sync()
                    samples.append((perf_counter()-start)*1000)
                assert calls.nominal_calls==calls.other_calls==steps and calls.n1_calls==0
                torch.testing.assert_close(traced.shares[-1],baseline.shares[-1],rtol=0.,atol=0.)
            model.empty_solve_seconds=[]
            run()
            extra=sum(model.empty_solve_seconds)*1000
            model.empty_solve_seconds=None
            results.append(dict(seed=seed,steps=steps,ms=samples,median_ms=median(samples),
                                per_step_ms=median(samples)/steps,empty_only_ms_separate=extra,
                                calls=calls.to_dict()))
            print(seed,steps,median(samples),flush=True)
    _write_json(OUT/f"timing_{device}.json",dict(device=device,results=results,
                gpu=torch.cuda.get_device_name(0) if device=="cuda" else None,torch=torch.__version__))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("case",choices=(*datasets.WDNS,"cpu","cuda"))
    a=p.parse_args()
    torch.set_num_threads(1)
    enable_strict_determinism(0)
    if a.case in ("cpu","cuda"):
        clock(a.case)
    else:
        run(a.case)

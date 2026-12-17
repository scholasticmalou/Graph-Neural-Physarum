"""Frozen v1 paired-action audits on signed inputs, CPU double precision."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch

from equal_future import align, pack, report
from experiments.unification.replay_release import case, load, INPUTS
from src.genfp_unified import History
from src.determinism import sha256_file as sha

OUT = Path("archive/genfp_c4_fork_20261217")
TABLE = Path("archive/genfp_shared_tasks_20261216/cases.csv")
PROTOCOL = Path("experiments/protocols/GENFP_C4_FORK_2026-12-17.md")


def field(ds,task,x,ref,bill):
    ds.chart.require_feasible(x)
    obs = ds.observe(x, reference=ref)
    bill["loaded"] += len(x)
    bill["references"] += obs.reference_solves
    return obs, task.policy_input(obs)


def details(task,obs,start):
    cost, margin, _ = task.score(obs,start)
    eq = obs.equilibrium
    obj = eq.service
    read = eq.state.q.abs() if obj.edge else eq.state.p
    gap = (obj.direction*(obj.limit-read)).relu().masked_fill(~obj.mask,0.)
    assert torch.equal(margin>=0, (gap<=obj.tolerance).all(1))
    return cost,gap


def write(eq,raw,x,y):
    # The hidden state was written from x; the forecast must refer to y actually used.
    response = eq.response
    update, = response.forward(response.pulse(y-x))
    return History(raw.hidden,raw.margin,eq.service.margin(eq.estimate(update)))


def run_pair(ds,task,start,models,driver,x,hidden,t,bill):
    current = torch.stack([x,x])
    histories = [hidden[driver]]*2
    paths, costs, gaps = [current], [], []
    for j in range(t-1,16):
        step, fees, states, pending, equations = [],[],[],[],[]
        for i,u in enumerate(current):
            obs,eq = field(ds,task,u,j<15,bill)
            equations.append(eq)
            c,gap = details(task,obs,start)
            fees.append(c)
            states.append(gap)
            if j<15:
                k = i if j==t-1 else driver
                v, raw, _ = models[k](eq,ds.chart,u,hidden[k] if j==t-1 else histories[i])
                step.append(v)
                pending.append(raw)
                bill["net"] += len(x)
        costs.append(torch.stack(fees))
        gaps.append(torch.stack(states))
        if j<15:
            y, _ = align(current,torch.stack(step))
            if j==t-1:
                pending = [pending[driver]]*2
            histories = [write(equations[i],pending[i],current[i],y[i]) for i in (0,1)]
            bill["forecast"] += 2*len(x)
            current = y
            paths.append(y)
    cost = torch.stack(costs,2).numpy()
    eps = np.full(len(x),1.e-8) if task.power_weight is not None else 1.e-8*start.power.numpy()
    return pack(torch.stack(paths,2).numpy(),cost,torch.stack(gaps,2).numpy(),
                eq.service.tolerance,eps)


def check(case_id, ds, task, fixture, models, cuts, bill):
    x0 = ds.initial
    for driver in (0,1):
        x, hist = x0,[None,None]
        for j in range(16):
            obs,eq = field(ds,task,x,j<15,bill)
            if j==0:
                start = obs
            if fixture is not None:
                truth = fixture["truth"][driver]
                cost, margin, _ = task.score(obs,start)
                torch.testing.assert_close(x,truth["x"][j],rtol=1.e-8,atol=1.e-9)
                torch.testing.assert_close(cost,truth["j"][j],rtol=1.e-8,atol=1.e-8)
                assert torch.equal(margin>=0,truth["ok"][j])
                bill["regression"] += len(x)
            if j+1 in cuts:
                yield driver,j+1,run_pair(ds,task,start,models,driver,x,hist,j+1,bill)
            if j==15:
                break
            y, raw, _ = models[driver](eq,ds.chart,x,hist[driver])
            bill["net"] += len(x)
            hist[driver] = raw
            if j+1<max(cuts):
                _,shadow,_ = models[1-driver](eq,ds.chart,x,hist[1-driver])
                hist[1-driver] = write(eq,shadow,x,y)
                bill["net"] += len(x)
                bill["forecast"] += len(x)
            x = y


def streams(job):
    name, path, source, meta = job
    if source=="linear_real":
        from linear_stress import setup
        ds,task,_,_ = setup(meta["raw"], meta["gamma"],meta["panel"])
        for_index = [dict(task=meta["panel"],label=str(meta["gamma"]),graph=meta["graph"],
                          case=name+"/"+str(i)) for i in range(len(ds.initial))]
        yield name, ds, task, None, for_index
    elif source=="micro_real":
        data = torch.load(path, map_location="cpu",weights_only=True)["secomb"]
        ds,task = case("micro","static",data)
        yield name,ds,task,None,[dict(task="anatomy",label="single",graph=name,case=name)]
    else:
        packet = torch.load(path,map_location="cpu",weights_only=True)
        for key,fixture in packet["blocks"].items():
            ds,task = case(packet["kind"], key, fixture)
            order = sorted(meta[key],key=lambda v:int(v["case"].split("/")[-1]))
            assert len(ds.initial)==len(order)
            yield key,ds,task,fixture,order


@torch.no_grad()
def work(job):
    name,_,source,_ = job
    dest = OUT/source
    dest.mkdir(parents=True,exist_ok=True)
    path = dest/(name+".json")
    if path.exists():
        state = json.loads(path.read_bytes())
        assert state["pin"]==PIN and state["sha"]==sha(path.with_suffix(".npz"))
        return state["bill"]
    tick = time.monotonic()
    torch.set_num_threads(1)
    models = [load(SERVICE/"models",s,"cpu") for s in (0,1)]
    bill = dict(loaded=0,net=0,forecast=0,references=0,regression=0)
    vals, rows = {},[]
    cuts = (1,) if source.endswith("real") else (1,5)
    for block,ds,task,fixture,items in streams(job):
        for seed,t,z in check(name,ds,task,fixture,models,cuts,bill):
            prefix = f"{block}/{seed}/{t}"
            for r,m in zip(report(z),items,strict=True):
                rows.append(dict(source=source,name=name,block=block,seed=seed,t=t,
                                 **{k:m[k] for k in ("task","label","graph","case")},
                                 **{k:v.item() if hasattr(v,"item") else v for k,v in r.items()}))
            vals.update({prefix+"/"+k:v for k,v in z.items()})
    np.savez_compressed(path.with_suffix(".npz"),**vals)
    bill.update(seconds=time.monotonic()-tick,pairs=len(rows))
    rec = dict(bill=bill,pin=PIN,sha=sha(path.with_suffix(".npz")),rows=rows)
    path.with_suffix(".tmp").write_text(json.dumps(rec,allow_nan=False))
    path.with_suffix(".tmp").replace(path)
    return bill


def tasks(real):
    if real:
        path = Path("archive/genfp_linear_stress_20261216/inputs.json")
        from linear_stress import INPUT_SHA
        assert sha(path)==INPUT_SHA
        for graph,g in json.loads(path.read_bytes())["records"].items():
            if "excluded" in g:
                continue
            primary = "grid" if "angles" in g else "peak"
            for panel in (primary,"mixed","function"):
                if primary=="grid" and panel=="function":
                    continue
                for gamma in ((1.,) if panel=="function" else (.5,1.5)):
                    name = graph.replace(":","_")+f"_{panel}_{gamma}"
                    yield name,path,"linear_real",dict(raw=g,gamma=gamma,panel=panel,graph=graph)
        path = SERVICE/"archive/genfp_service_stress_20261216/source/micro.pt"
        assert sha(path)=="653f550d2e9f7948ba2730883ee19a5651454d1d00a437936920f76d7e711250"
        yield "secomb",path,"micro_real",None
        return
    assert sha(INPUT/"index.json")==INPUTS
    pins = json.loads((INPUT/"index.json").read_bytes())["files"]
    panels = {}
    with TABLE.open() as f:
        for row in csv.DictReader(f):
            if row["kind"] not in ("elec","paired","micro"):
                continue
            name,block,_ = row["case"].split("/")
            panels.setdefault(name,{}).setdefault(block,[]).append(row)
    for name in sorted(panels,key=lambda x:(not x.startswith("elec"),x)):
        path = INPUT/(name+".pt")
        assert sha(path)==pins[name]
        yield name,path,"micro" if name.startswith("micro") else "linear",panels[name]


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["gate","synthetic","real"])
    parser.add_argument("inputs",type=Path)
    parser.add_argument("service",type=Path)
    args = parser.parse_args()
    SERVICE,INPUT = args.service,args.inputs
    sys.path.append(str(Path(__file__).resolve().parents[1]/"transfer"))
    OUT.mkdir(exist_ok=True,parents=True)
    PIN = {str(p):sha(p) for p in [Path(__file__),Path(__file__).with_name("equal_future.py"),
                                  PROTOCOL,TABLE,SERVICE/"models/manifest.json"]}
    manifest = OUT/"gate.json"
    jobs = list(tasks(args.mode=="real"))
    if args.mode=="gate":
        for name in ("elec002","paired_24_0","micro_id_24_small"):
            print(name,work(next(j for j in jobs if j[0]==name)),flush=True)
        manifest.write_text(json.dumps(PIN,indent=2))
    else:
        assert json.loads(manifest.read_bytes())==PIN
        if args.mode=="real":
            assert json.loads((OUT/"synthetic.json").read_bytes())["pin"]==PIN
        results = {}
        with ProcessPoolExecutor(9) as pool:
            for job,res in zip(jobs,pool.map(work,jobs),strict=True):
                results[job[0]]=res
                if len(results)%10==0:
                    print(len(results),len(jobs),job[0],flush=True)
        pairs=sum(v["pairs"] for v in results.values())
        assert pairs==(790 if args.mode=="real" else 5660), pairs
        (OUT/(args.mode+".json")).write_text(json.dumps(dict(pin=PIN, jobs=results),indent=2))
        print(args.mode,pairs,flush=True)

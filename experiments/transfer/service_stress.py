"""Ordered U15-C2/C3/C4 frozen replay and development stress. CPU FP64."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.baselines.score_linear import U11_INDEX, U15, INPUTS, verified, write_csv
from experiments.baselines.service_metrics import extra_reference, numerical, replay, score
from experiments.unification.replay_release import case, load
from src.determinism import sha256_file as sha
from src.genfp import design

EXPECTED = {"water":(64,5),"micro":(647,1),"heat":(192,144)}
MODELS = Path("models")
BASE = Path("archive/genfp_service_stress_20261216")
PUBLIC = BASE/"source"
TASKS = Path("archive/genfp_shared_tasks_20261216")
INTAKE = "638d89f0e151b0804adca2d8823cc8c3a07402314a15cb1476eef14bf59868b9"


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(path)


def measurements(kind, sample):
    ds, task = case(kind, "static",sample)
    node, edge = int(ds.top.node_mask.sum()), int(ds.top.edge_mask.sum())
    info = dict(nodes=node,edges=edge)
    if kind=="water":
        info["task"] = "W-unequal" if ds.empty is not None else "W-equal"
    elif kind=="micro":
        info["task"] = "M-N"
    else:
        info["task"] = "T-radiation"
    return info


def run_method(ds,task,method,extra):
    tick = perf_counter()
    if method.startswith("shared"):
        net = load(MODELS,int(method[-1]),"cpu")
        tick = perf_counter()
        d = design(net,ds,task)
        x,take,j = d.shares,torch.ones_like(d.feasible),d.cost
        bill = dict(d.calls, gradient=0)
        assert bill["reference_solves"]==int(extra)*15*len(ds.initial)
    else:
        x,take,j,bill = numerical(ds,task,31 if extra else 16,method=="BT")
    return x,take,j,dict(**bill,seconds=perf_counter()-tick)


def historical(job):
    packet = torch.load(verified(job["u13"],job["fixture"]),map_location="cpu",weights_only=True)
    assert packet["kind"]==job["kind"]
    header = read(verified(job["u11"],job["control"]))
    tables = []
    with np.load(verified(job["u11"].with_suffix(".npz"),header["data"])) as arr:
        for block,sample in packet["blocks"].items():
            trials = {}
            for seed in (0,1):
                g = sample["truth"][seed]
                assert g["source"]==header["blocks"][block]["equal"+str(seed)]["reference"]
                trials["shared"+str(seed)] = g["x"],torch.ones_like(g["ok"]),g["j"],g["ok"]
            for method in ("MD","BT"):
                trials[method] = tuple(torch.from_numpy(arr[f"{block}/{method}/{k}"])
                                       for k in ("x","take","j","ok"))
            meta = sorted(job["blocks"][block],key=lambda r:int(r["case"].split("/")[-1]))
            tables.append((block,sample,meta,trials))
    return tables


@torch.no_grad()
def worker(job):
    torch.set_num_threads(1)
    directory = job["directory"]
    name,kind = job["name"],job["kind"]
    dest = directory/(name+".json")
    if dest.exists():
        saved = read(dest)
        if saved["pin"] != job["pin"] or sha(dest.with_suffix(".npz"))!=saved["raw"]:
            raise RuntimeError(f"Do not mix old and new snapshots: {dest}")
        return name
    if job["live"]:
        sample = job["sample"]
        meta = dict(job["meta"],**measurements(kind,sample))
        tables = [("static",sample,[meta],None)]
    else:
        tables = historical(job)
    rows,bills,values = [],[],{}
    for block,sample,meta,trials in tables:
        ds,task = case(kind,block,sample)
        assert len(ds.initial)==len(meta)
        extra = extra_reference(kind,ds)
        for method in ("shared0","shared1","MD","BT"):
            start = perf_counter()
            if trials is None or job["gate"]:
                x,take,j,bill = run_method(ds,task,method,extra)
                bills.append(dict(job=name,block=block,method=method,phase="live" if job["live"] else "gate",
                                  n=len(ds.initial),**bill))
                if trials is not None:
                    y,accept,old,_ = trials[method]
                    torch.testing.assert_close(x,y,atol=1.e-9,rtol=1.e-8)
                    torch.testing.assert_close(j,old,atol=1.e-8,rtol=1.e-8)
                    assert torch.equal(take,accept)
            if trials is not None:
                x,take,j,ok = trials[method]
            else:
                ok = None
            elapsed = perf_counter()-start
            data = replay(ds,task,x,take,j,ok)
            for i,v in enumerate(meta):
                if "feasible0" in v:
                    assert bool(data["ok"][0,i])==bool(int(v["feasible0"]))
                    assert int(v["objects"])==data["objects"][0,i]
                    assert int(v["recovery"])==int(task.recovery)
                if kind=="heat":
                    v["watts"] = int(round(float(ds.hot.heat.sum())))
            rows.extend(score(meta,method,data,extra))
            key = block+"/"+method+"/"
            values.update({key+k:v for k,v in data.items()})
            if job["live"]:
                values[key+"x"] = x.numpy()
            bills.append(dict(job=name,block=block,method=method,phase="score",n=len(ds.initial),
                              loaded=int(take.numel()),seconds=perf_counter()-start-elapsed))
    raw = dest.with_suffix(".npz")
    np.savez_compressed(raw,**values)
    save(dest,dict(pin=job["pin"],raw=sha(raw),rows=rows,bills=bills))
    return name


def jobs_for(kind,u13,u11):
    inputs = read(verified(u13/"index.json",INPUTS))["files"]
    control = read(verified(u11/"complete.json",U11_INDEX))["files"]
    tasks = read(verified(TASKS/"manifest.json",U15))
    with verified(TASKS/"cases.csv",tasks["cases"]).open() as f:
        rows = [r for r in csv.DictReader(f) if r["kind"]==kind]
    assert len(rows)==EXPECTED[kind][0]
    blocks = {}
    for v in rows:
        name,b,_ = v["case"].split("/")
        blocks.setdefault(name,{}).setdefault(b,[]).append(v)
    return [dict(kind=kind,name=name,live=False,gate=i==0,blocks=blocks[name],
                 u13=u13/(name+".pt"),u11=u11/(name+".json"),fixture=inputs[name],control=control[name])
            for i,name in enumerate(sorted(blocks))]


def stress_jobs(kind,jobs,intake):
    inputs = torch.load(verified(PUBLIC/(kind+".pt"),intake["public"][kind]),weights_only=True,map_location="cpu")
    def live(name,sample,graph,label):
        return dict(kind=kind,name=name,live=True,gate=False,sample=sample,
                    meta=dict(case=name,graph=graph,kind=kind,label=label))
    if kind!="heat":
        return [live(name,v,name,"static") for name,v in inputs.items()]
    out = []
    for j in jobs:
        meta, = j["blocks"][j["name"]]
        if meta["label"] not in ("R295_swap0_36","R295_swap0_72"):
            continue
        packet = torch.load(verified(j["u13"],j["fixture"]),weights_only=True,map_location="cpu")
        old = packet["blocks"][j["name"]]
        net = old["inputs"]["network"]
        assert [v for v in net["fixed"] if v]==[295.,295.]
        for label,temp in inputs.items():
            anchors = iter((temp["interface"],temp["base"]))
            fixed = tuple(next(anchors) if v else 0. for v in net["fixed"])
            new = dict(net,fixed=fixed,ambient=temp["shield"])
            sample = dict(initial=old["initial"],inputs=dict(network=new))
            out.append(live(j["name"]+"_"+label,sample,meta["graph"],label))
    return out


def stage(pool,kind,jobs,scope,pin):
    out = BASE/(kind+"_"+scope)
    out.mkdir(exist_ok=True,parents=True)
    assert len({j["name"] for j in jobs})==len(jobs)
    for j in jobs:
        j.update(directory=out,pin=pin)
    # Run one deterministic regression before launching the rest of a domain.
    first, *rest = jobs
    print(kind,scope,"first",worker(first),flush=True)
    for i,key in enumerate(pool.map(worker,rest),2):
        if i%25==0 or i==len(jobs):
            print(kind,scope,i,len(jobs),key,flush=True)
    rows,bills = [],[]
    files = {}
    for j in jobs:
        path = out/(j["name"]+".json")
        rec = read(path)
        assert rec["pin"]==pin and rec["raw"]==sha(path.with_suffix(".npz"))
        rows.extend(rec["rows"])
        bills.extend(rec["bills"])
        files[path.name] = sha(path)
        files[path.with_suffix(".npz").name] = rec["raw"]
    target = EXPECTED[kind][int(scope=="stress")]
    assert len(rows)==target*4*7*2
    assert len({(r["case"],r["method"],r["cut"],r["selection"]) for r in rows})==len(rows)
    write_csv(out/"delivery.csv",rows)
    write_csv(out/"cost.csv",bills)
    for key in ("delivery.csv","cost.csv"):
        files[key] = sha(out/key)
    save(out/"complete.json",dict(pin=pin,files=files,configs=target,rows=len(rows),torch=torch.__version__,
                                  states=sum(v["loaded"] for v in bills if v["phase"]=="score")))
    print("PASS",kind,scope,target,flush=True)


def main(args):
    assert __debug__
    torch.set_num_threads(1)
    intake = read(verified(PUBLIC/"intake.json",INTAKE))
    for key,h in intake["models"].items():
        verified(MODELS/key,h)
    pin = dict(metrics=sha(Path("experiments/baselines/service_metrics.py")),script=sha(Path(__file__)),
               package=intake["package"],inputs=INTAKE,protocol=sha(args.protocol),u11=U11_INDEX,u13=INPUTS)
    with ProcessPoolExecutor(args.workers) as pool:
        for kind in EXPECTED:
            jobs = jobs_for(kind,args.u13,args.u11)
            stage(pool,kind,jobs,"synthetic",pin)
            stage(pool,kind,stress_jobs(kind,jobs,intake),"stress",pin)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("u13",type=Path)
    parser.add_argument("u11",type=Path)
    parser.add_argument("protocol",type=Path)
    parser.add_argument("--workers",type=int,default=8)
    main(parser.parse_args())

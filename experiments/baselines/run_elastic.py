"""Run or resume the preregistered U16-B elastic local planning control."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np
import torch

from experiments.baselines.external_admission import select, load_sample, TASKS
from experiments.baselines.elastic_sqp import derivative_check, rollout, solve_step
from experiments.baselines.service_metrics import extra_reference
from experiments.unification.budget_delivery import select as indices
from src.determinism import sha256_file as sha

PROTOCOL = Path("experiments/protocols/GENFP_U16_ELASTIC_2026-12-16.md")
CODE = Path(__file__).with_name("elastic_sqp.py")
PACK = TASKS/"public/tasks.pt"
DATA = None


def prepare():
    global DATA
    torch.set_num_threads(1)
    if DATA is None:
        DATA = torch.load(PACK,map_location="cpu",weights_only=True)


def save(dst, obj):
    tmp = dst.with_suffix(".part")
    tmp.write_text(json.dumps(obj,allow_nan=False))
    tmp.replace(dst)


def problem(row):
    ds,task = load_sample(DATA,row)
    return ds,task,30 if extra_reference(row["kind"],ds) else 15


def gate(rows):
    prepare()
    hard = next(r for r in rows if r["task"]=="M-event" and r["nodes"]=="300")
    examples = [r for r in select() if int(r["objects"])]+[hard]
    zero = np.zeros(2)
    half = np.ones(2)*.5
    point,log = solve_step(half,zero,np.ones(2),np.array([1.,-1.]),np.array([-1.]),zero[None],.1)
    assert log["solved"] and abs(log["slack"]-1)<1.e-6 and np.linalg.norm(point-half,1)<=.200001
    for case in examples:
        ds,task,steps = problem(case)
        error = derivative_check(ds,task)
        f,x,t = rollout(ds,task,steps)
        assert all(z["solved"] for z in f[1:]) and abs(x[1]-x[0]).sum()>1.e-8
        assert any(z["take"] for z in f[1:])
        assert t<30.,(case,t)
        result = dict(case=case["case"],error=error,seconds=t,tv=float(.5*abs(x[1]-x[0]).sum()),
                      rejected=sum(not z["take"] for z in f),steps=steps)
        print(result,flush=True)
        yield result


def score(frames,cut):
    f = frames[:cut]
    j,ok,take = [np.array([r[k] for r in f])[:,None] for k in ("cost","ok","take")]
    last,best,first,losses = [int(a[-1,0]) for a in indices(j,ok,take)]
    out = dict(first=first,losses=losses,held=first>=0 and losses==0,
               rejected=int((~take).sum()),failures=sum(not r["solved"] for r in f[1:]))
    for rule,t in (("best",best),("last",last)):
        out[rule] = dict(at=t,ok=bool(t>=0 and f[t]["ok"]),win=bool(t>=0 and f[t]["win"]),
                         cost=f[t]["cost"] if t>=0 else None,gap=f[t]["gap"] if t>=0 else None)
    return out


def run_job(job):
    path,batch,pin = job
    dest = path.with_suffix(".json")
    datafile = path.with_suffix(".npz")
    if dest.exists():
        cached = json.loads(dest.read_bytes())
        assert cached["pin"]==pin and cached["raw"]==sha(datafile)
        return cached["records"]
    records,raw = [],{}
    for r in batch:
        ds,task,n = problem(r)
        f,x,elapsed = rollout(ds,task,n)
        assert bool(int(r["feasible0"]))==f[0]["ok"]
        key = r["case"]
        raw[key+"/x"] = x
        for field in f[1]:
            raw[key+"/"+field] = np.array([a[field] for a in f if field in a])
        summary = {cut:score(f,int(cut) if cut!="full" else len(f))
                   for cut in ("2","4","6","8","11","16","full")}
        records.append(dict(**r,n=len(f),seconds=elapsed,iterations=sum(z["iterations"] for z in f[1:]),
                            columns=sum(z["columns"] for z in f[1:]),initial=f[0]["cost"],scores=summary))
    np.savez_compressed(datafile,**raw)
    save(dest,dict(raw=sha(datafile),pin=pin,records=records))
    return records


def main(args):
    assert __debug__
    select()
    pin = dict(protocol=sha(PROTOCOL),code=sha(CODE),run=sha(Path(__file__)),data=sha(PACK))
    with (TASKS/"cases.csv").open() as handle:
        rows = [r for r in csv.DictReader(handle) if int(r["objects"])>0]
    assert len(rows)==1223
    if args.gate:
        save(args.path,dict(pin=pin,results=list(gate(rows))))
        return
    checked = json.loads(args.check.read_bytes())
    assert checked["pin"]==pin and len(checked["results"])==12
    args.path.mkdir(parents=True,exist_ok=True)
    jobs = [(args.path/f"part{i:04d}",rows[i:i+8],pin) for i in range(0,len(rows),8)]
    records = []
    with ProcessPoolExecutor(args.workers,initializer=prepare) as pool:
        for i,result in enumerate(pool.map(run_job,jobs)):
            records.extend(result)
            if i%10==0 or len(records)==len(rows):
                print(len(records),result[-1]["case"],flush=True)
    assert len(records)==len({r["case"] for r in records})==1223
    save(args.path/"complete.json",dict(pin=pin,files={p.name:sha(p) for p in args.path.glob("part*")},
                                       rows=len(records),failures=sum(r["scores"]["full"]["failures"] for r in records)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--gate",action="store_true")
    p.add_argument("--check",type=Path,default=Path("sq_gate.json"))
    p.add_argument("--workers",type=int,default=8)
    main(p.parse_args())

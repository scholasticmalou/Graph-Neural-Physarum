"""Validate U18 at candidate level. Each solver pays its real length, not padded frames."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.baselines.eval_external import score, cuts, extra_reference
from experiments.baselines.external_admission import TASKS, load_sample, select
from experiments.baselines.matrix_fit import (
    ROOT, CELLS, EPOCHS, PublicGraph, init, old, read, sha, save, pin,
)
from experiments.baselines.transfer_eval import dispatch, validation

PUBLIC = None
EXTRA = {}


def inputs(domain,phase):
    global PUBLIC
    if phase=="public":
        select()
        PUBLIC = torch.load(TASKS/"public/tasks.pt",weights_only=True,map_location="cpu")
        with (TASKS/"cases.csv").open() as f:
            rows = [r for r in csv.DictReader(f)
                    if (r["task"]=="L-function-guard" if domain=="function" else r["kind"]==domain)]
        assert len(rows)==dict(micro=647,water=64,heat=192,function=320)[domain]
        return rows
    records = []
    if domain in ("water","micro"):
        for tag in (("val",) if phase=="valid" else ("fresh22","fresh42")):
            data = old.unpack(domain+"_"+tag)
            for key,ds,task in old.individual(data,domain,tag):
                _,i,label,stress = key.split("/")
                EXTRA[key] = ds,task
                records.append(dict(case=key,graph=tag+"/"+i,task=domain[0].upper()+"-"+label,
                                    stress=int(stress),kind=domain))
    else:
        for key,item in validation(domain):
            if domain=="function" and key.split("_")[1]=="0":
                continue
            EXTRA[key] = item
            records.append(dict(case=key,kind=domain,task=domain,graph=key.split("_")[0]))
    return records


@lru_cache(None)
def model(cell,seed):
    method,domain = cell.split("_")
    folder = ROOT/"fit"/(cell+str(seed))
    log = read(folder/"complete.json")
    assert log["pin"]==pin() and log["seed"]==seed and log["cell"]==cell
    assert log["epochs"]==EPOCHS[domain] and log["weights"]==sha(folder/"end.pt")
    assert log["history"]==sha(folder/"history.json")
    net,_,_ = init(method,seed)
    net.load_state_dict(torch.load(folder/"end.pt",weights_only=True,map_location="cpu"))
    return net.eval().requires_grad_(False)


def predict(net,method,ds,task,seed,key):
    if method=="fs":
        return dispatch(ds,task,net)
    start = perf_counter()
    with torch.no_grad():
        g = PublicGraph(ds,task)
        assert g.constraint.any()
        if method=="pdl":
            z = net(g)
            g.measure(z)
            xs = [g.shares(z)]
        else:
            assert method=="cdu"
            # A single, case-stable draw. No search over multiplier initializations.
            torch.manual_seed(18180000+seed*100000+int(hashlib.sha256(key.encode()).hexdigest()[:8],16))
            xs = [g.shares(z) for z,_,_ in net(g,g.random_multiplier())]
        x = torch.stack([ds.initial,*xs])
        assert len(x)==g.bills==(2 if method=="pdl" else 8)
        return x,np.ones(len(x),bool),dict(loaded=len(x),gradient=0,seconds=perf_counter()-start)


def assess(job):
    file,lock,rows = job
    torch.set_num_threads(1)
    cell,phase = lock["cell"],lock["phase"]
    method,domain = cell.split("_")
    npz = file.with_suffix(".npz")
    if file.exists():
        prev = read(file)
        assert prev["lock"]==lock and sha(npz)==prev["sha"]
        return len(prev["rows"])
    out,raw = [],{}
    for row in rows:
        key = row["case"]
        ds,task = load_sample(PUBLIC,row) if phase=="public" else EXTRA[key]
        for seed in (0,1):
            x,take,bill = predict(model(cell,seed),method,ds,task,seed,key)
            values = score(ds,task,x,take)
            assert np.isfinite(values["cost"]).all() and np.isfinite(values["gap"]).all()
            if phase=="public":
                assert bool(int(row["feasible0"]))==values["ok"][0]
            # 'micro' in U16 cuts was the CDU-only branch; a micro repair can exceed 8.
            scores = cuts(values,"all","FSNet" if method=="fs" else method,extra_reference(domain,ds))
            if method!="fs":
                scores["native"] = scores["16"]
            if domain=="function":
                parts = []
                for design in x:
                    obs = ds.observe(design,reference=False)
                    parts.append([float(obs.power[0]),float(obs.potential[0])])
                values["parts"] = np.array(parts)
                bill["extra_score"] = len(parts)
            bill["rescore"] = len(x)
            raw.update({key+"/"+str(seed)+"/"+field:value for field,value in values.items()})
            out.append(dict(row=row,seed=seed,bill=bill,initial=bool(values["ok"][0]),
                            cost0=float(values["cost"][0]),scores=scores))
    np.savez_compressed(npz,**raw)
    save(file,dict(rows=out,lock=lock,sha=sha(npz)))
    return len(out)


def evaluate(cell,workers):
    torch.set_num_threads(1)
    domain = cell.split("_")[1]
    dest = ROOT/"assessment"/cell
    dest.mkdir(parents=True,exist_ok=True)
    frozen = pin()
    weights = [sha(ROOT/"fit"/(cell+str(s))/"end.pt") for s in range(2)]
    stamp = dict(cell=cell,pin=frozen,weights=weights,evaluator=sha(Path(__file__)),
                 helpers={k:sha(Path(__file__).with_name(k+".py")) for k in
                          ("eval_external","transfer_eval","service_metrics")})
    counts = {}
    for phase in (("valid","public","fresh") if domain=="water" else ("valid","public")):
        data = inputs(domain,phase)
        lock = dict(stamp,phase=phase)
        jobs = [(dest/f"{phase}{i:04d}.json",lock,data[i:i+8]) for i in range(0,len(data),8)]
        if workers==1:
            counts[phase] = sum(map(assess,jobs))
        else:
            with ProcessPoolExecutor(workers,mp_context=mp.get_context("fork")) as pool:
                counts[phase] = sum(pool.map(assess,jobs))
        assert counts[phase]==2*len(data)
        print(cell,phase,counts[phase],flush=True)
    save(dest/"complete.json",dict(**stamp,counts=counts,files={
        f.name:sha(f) for f in dest.glob("*") if f.name!="complete.json"}))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cell",choices=CELLS)
    p.add_argument("--workers",type=int)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Run with checks enabled")
    evaluate(args.cell,args.workers or (10 if args.cell=="fs_micro" else 2))

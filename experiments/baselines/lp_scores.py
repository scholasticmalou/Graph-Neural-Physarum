"""Same-matrix evaluation. Audit raw, upstream restoration and common scaling independently."""
import ast
import csv
from collections import defaultdict
import json
import time
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.baselines.lp_admission import UPSTREAM, digest, violation
from experiments.baselines.lp_panels import OUT, CONFIG, TASKS, EVAL, dataset, check_sources, fingerprint
from experiments.baselines.lp_models import MODELS, build, pack, infer
from experiments.baselines.lp_train import bootstrap, stamp, mse

TOL=CONFIG["feasibility"]


def scale(a,z,packing):
    x=np.maximum(z,0.)
    load=a@x
    scale=load.max() if packing else load.min()
    if not np.isfinite(scale) or scale<=0:
        return None
    return x/scale


def repair_function(task,name):
    # Three functions are nested inside the authors' test loops; never execute those loops.
    file="test_gnns.py" if name=="gcn" else "test_model3.py" if task=="packing" else "test_covering.py"
    symbol="restore_feas_covering" if name=="gcn" and task=="covering" else "restore_feas_LP"
    path=UPSTREAM/file
    assert digest(path)==CONFIG["files"][path.as_posix()]
    tree=ast.parse(path.read_bytes())
    fn,=[f for f in ast.walk(tree) if isinstance(f,ast.FunctionDef) and f.name==symbol]
    tree.body=[fn]
    scope=dict(torch=torch,time=time,np=np)
    exec(compile(tree,str(path),"exec"),scope)
    return scope[symbol]


def upstream_repair(fn,a,z):
    try:
        return fn(torch.tensor(a,dtype=torch.float32),torch.tensor(z[:,None],dtype=torch.float32)).double().numpy().ravel()
    except ZeroDivisionError:
        return None


def quality(a,x,packing,opt):
    valid=x is not None and np.isfinite(x).all()
    err=violation(a,x,packing) if valid else None
    ok=valid and err<=TOL
    cost=x.sum() if valid else None
    return dict(valid=int(valid),ok=int(ok),residual=err,cost=cost,
                gap=abs(cost/opt-1) if ok else None)


def write_csv(name,data):
    with (OUT/name).open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def metadata():
    result={}
    for task in TASKS:
        for name in MODELS:
            for seed in CONFIG["seeds"]:
                label=f"{task}_{name}_{seed}"
                rec=json.loads((OUT/(label+".json")).read_text())
                assert rec["weights"]==digest(OUT/(label+".pt")) and rec["stamp"]==stamp()
                assert (rec["task"],rec["method"],rec["seed"])==(task,name,seed)
                hist=rec["history"]
                assert len(hist)==CONFIG["epochs"] and sum(x["updates"] for x in hist)==1256
                assert rec["best_epoch"]==min(hist,key=lambda x:x["valid"])["epoch"]
                result[task,name,seed]=rec
    for seed in CONFIG["seeds"]:
        orders={tuple(h["order"] for h in r["history"]) for r in result.values() if r["seed"]==seed}
        assert len(orders)==1
    return result


@torch.no_grad()
def check_initial(meta):
    """Reconstruct epoch zero on validation before accessing any development matrices."""
    checks={}
    for (task,name,seed),rec in meta.items():
        bootstrap(seed)
        if name=="gcn":
            torch.set_num_threads(4)
        data=dataset(task,"valid")
        model=build(task,name).float().eval()
        total=0.
        for j in range(0,len(data),CONFIG["batch"]):
            b=pack(data[j:j+CONFIG["batch"]],"cpu")
            total+=mse(infer(model,b),b).item()*len(b[0])
        initial=total/len(data)
        best=rec["history"][rec["best_epoch"]-1]["valid"]
        assert np.isfinite(initial) and initial>best,(task,name,seed,initial,best)
        checks[f"{task}_{name}_{seed}"]=dict(initial=initial,selected=best)
    (OUT/"initial.json").write_text(json.dumps(checks,indent=2))
    bootstrap(0)


@torch.no_grad()
def measure(task,name,seed,rec,items):
    packing=task=="packing"
    label=f"{task}_{name}_{seed}"
    net=build(task,name).float().eval()
    net.load_state_dict(torch.load(OUT/(label+".pt"),weights_only=True,map_location="cpu"))
    fn=repair_function(task,name)
    batches=[items[k:k+CONFIG["batch"]] for k in range(0,len(items),CONFIG["batch"])]
    infer(net,pack(batches[0],"cpu"))
    t0=perf_counter()
    guesses=[]
    for part in batches:
        batch=pack(part,"cpu")
        pred=infer(net,batch).double().numpy()
        guesses.extend(z[:len(y)] for z,(_,y) in zip(pred,part,strict=True))
    forward=perf_counter()-t0
    outputs={}
    rows=[]
    for i,((a,y),z) in enumerate(zip(items,guesses,strict=True)):
        for mode in ("raw","author","common"):
            t0=perf_counter()
            x=z if mode=="raw" else upstream_repair(fn,a,z) if mode=="author" else scale(a,z,packing)
            duration=perf_counter()-t0 if mode!="raw" else 0.
            metrics=quality(a,x,packing,y.sum())
            rows.append(dict(task=task,method=name,seed=seed,i=i,matrix=fingerprint(a),mode=mode,
                optimum=y.sum(),**metrics,repair_s=duration))
            if metrics["valid"]:
                outputs[f"{label}/{i}/{mode}"]=x
    return rows,outputs,dict(task=task,method=name,seed=seed,params=rec["params"],
        selected=rec["best_epoch"],updates=sum(e["updates"] for e in rec["history"]),
        valid=rec["history"][rec["best_epoch"]-1]["valid"],fit_s=rec["seconds"],
        forward_s=forward,author_s=sum(r["repair_s"] for r in rows if r["mode"]=="author"),
        common_s=sum(r["repair_s"] for r in rows if r["mode"]=="common"))


def report(records):
    grouped=defaultdict(list)
    for r in records:
        for seed in (r["seed"],"both"):
            grouped[r["task"],r["method"],seed,r["mode"]].append(r)
    results=[]
    for (task,method,seed,mode),g in grouped.items():
        gap=np.array([r["gap"] for r in g if r["ok"]])
        err=np.array([r["residual"] for r in g if r["valid"]])
        results.append(dict(task=task,method=method,seed=seed,mode=mode,n=len(g),valid=len(err),
                        feasible=len(gap),mean_gap_pct=100*gap.mean() if gap.size else None,
                        median_gap_pct=100*np.median(gap) if gap.size else None,
                        within1=(gap<=.01).sum(),within5=(gap<=.05).sum(),within10=(gap<=.1).sum(),
                        within20=(gap<=.2).sum(),max_violation=err.max() if err.size else None))
    matches=[]
    for task in TASKS:
        for mode in ("raw","author","common"):
            for seed in CONFIG["seeds"]:
                g,h=[grouped[task,n,seed,mode] for n in MODELS]
                assert [r["matrix"] for r in g]==[r["matrix"] for r in h]
                both=[(u["gap"],v["gap"]) for u,v in zip(g,h) if u["ok"] and v["ok"]]
                matches.append(dict(task=task,mode=mode,seed=seed,common=len(both),
                     gd_alone=sum(u["ok"] and not v["ok"] for u,v in zip(g,h)),
                     gcn_alone=sum(v["ok"] and not u["ok"] for u,v in zip(g,h)),
                     gd_better=sum(a+1e-10<b for a,b in both),gcn_better=sum(b+1e-10<a for a,b in both),
                     gd_minus_gcn_pp=100*np.mean([a-b for a,b in both]) if both else None))
    return results,matches


def main():
    bootstrap(0)
    check_sources()
    meta=metadata()
    check_initial(meta)
    records,outputs,timings=[],{},[]
    for (task,name,seed),rec in meta.items():
        r,a,t=measure(task,name,seed,rec,dataset(task,"eval"))
        records.extend(r)
        outputs.update(a)
        timings.append(t)
    assert len(records)==2400
    summary,matches=report(records)
    write_csv("lp_readouts.csv",records)
    write_csv("lp_summary.csv",summary)
    write_csv("lp_paired.csv",matches)
    write_csv("lp_timing.csv",timings)
    np.savez_compressed(OUT/"predictions.npz",**outputs)
    for d in summary:
        if d["seed"]=="both":
            print(*[d[k] for k in ("task","method","mode","feasible","mean_gap_pct","within10")])
    files={p.name:digest(p) for p in sorted(OUT.iterdir()) if p.name!="evaluation.json"}
    (OUT/"evaluation.json").write_text(json.dumps(dict(files=files,script=digest(__file__),
        data=digest(EVAL),stamp=stamp(),n=len(records)),indent=2))


if __name__=="__main__":
    main()

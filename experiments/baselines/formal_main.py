"""Paired terminal comparison across the four specified linear tasks, including invalid rows."""
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
from statistics import median
import numpy as np
import torch

from formal_summary import save,sha
from formal_linear import historical,score,read,_chart,enable_strict_determinism,batch_fingerprint, _chunks
from formal_suites import TASKS,ARCHIVE
from eval_genfp_factorized_main import _groups
import run_genfp as gen

NAME="GENFP_FORMAL_LINEAR_2026-12-14"
A=gen.LINEAR_TRANSFER_TASK
TASK_LIST=(A,*TASKS)
ARMS=("np","pi","fsbox","fs")
SIZES=dict(id=48,ood50=24,ood100=24,sndlib=26,ieee=5,tokyo=1)


def path_for(task,m,s):
    if task==A:
        return Path("linear" if m=="np" else "linear_free")/f"{m}{s}"
    return Path(task)/f"{m}{s}"


def panels(task):
    if task==A:
        yield from _groups()
    else:
        for key,spec in gen._split_specs("linear",False,task).items():
            if key in SIZES:
                yield "synthetic",key,gen.generate_delaunay_dataset(**spec,dtype=torch.float64)


def identity(r):
    return (r.get('group','synthetic'),r.get('key',r.get('split')),r['idx'])


def training(task,m,s,root,d):
    meta=d['model']
    if task==A and m=="np":
        src=historical(s)
        protocol=read(src/"protocol.json")
        history=protocol["models"]["3"]["history"]
        ckpt=src/"rung3/best.pt"
        elapsed=history[-1]['training_seconds']
    else:
        history=read(root/"history.json")
        ckpt=root/"best.pt"
        elapsed=meta['seconds']
    assert meta["seed"]==s and meta["method"]==m and meta["ckpt"]==sha(ckpt)
    assert len(history)==36 and meta["steps"]+sum(len(r.get("skipped",[])) for r in history)==840
    assert len(meta["sparse_indices"])==48
    if m=="np":
        selected=min(history,key=lambda r:r['selection_objective_t15'])
    else:
        assert meta["uncapped"]
        selected=min(history,key=lambda r:(-r['ok'],r["val_J"]))
    assert selected['epoch']==meta['epoch']
    return dict(task=task,method=m,seed=s,epoch=meta['epoch'],steps=meta["steps"],skipped=840-meta["steps"],
        train=meta["training_sha256"],val=meta["selection_sha256"],refs=meta["references_sha256"],
        order=meta["order_sha256"],weights=meta["ckpt"],seconds=elapsed,
        scores=sha(root/"frozen.json"),designs=sha(root/"designs.pt"))


def audit(task):
    torch.set_num_threads(1)
    enable_strict_determinism(0)
    rows,models,items=[],[],defaultdict(list)
    regime,gamma,w=gen.LINEAR_TASKS[task]
    for s in range(5):
        signatures=set()
        for m in ARMS:
            root=path_for(task,m,s)
            d=read(root/"frozen.json")
            info=training(task,m,s,root,d)
            models.append(info)
            signatures.add((info["train"],info["val"],info["refs"],info["order"]))
            cfg=d["model"]["task"]
            assert (cfg["regime"],cfg["gamma"],cfg["lambda_fail"])==(regime,gamma,w)
            assert (d["archive"]["synthetic"] if task==A else d["archive"])==ARCHIVE
            material=torch.load(root/"designs.pt",weights_only=True)
            for r,y in zip(d['rows'],material,strict=True):
                assert r['method']==m and r['seed']==s
                items[identity(r)].append((r,y))
        assert len(signatures)==1
    for group,key,pool in panels(task):
        fp=batch_fingerprint(pool)
        split=key if group=="synthetic" else group
        for i,g in enumerate(_chunks(pool,1)):
            pack=items.pop((group,key,i))
            inp=batch_fingerprint(g)
            assert len(pack)==20 and len({(r['method'],r["seed"]) for r,_ in pack})==20
            assert len({r["ref"] for r,_ in pack})==1
            c=_chart(g,cfg)
            for r,y in pack:
                assert (r["pool"],r["inputs"])==(fp,inp)
                assert not y[~c.edge_mask].any() and torch.isfinite(y).all()
                try:
                    checked=score(y,g,c,cfg)
                except FloatingPointError as exc:
                    assert str(exc)==r["failure"]=="Kirchhoff mass balance residual exceeds tolerance"
                    assert r["J"] is None and not r["feasible"]
                else:
                    assert all(r[k]==v for k,v in checked.items()),(r,checked)
                assert r["feasible"]==(r['positive'] and r["residual"]<=1e-6 and r['J'] is not None)
                if r["method"]=="np":
                    assert r["strict"]
                    if task==A:
                        assert abs(r["J"]/r["archived_J"]-1)<1.e-6
                if not r["positive"]:
                    fail="nonpositive"
                elif r["J"] is None:
                    fail="KCL"
                elif not r["feasible"]:
                    fail="material"
                else:
                    fail=None
                rows.append(r|dict(split=split,task=task,group=group,key=key,failure_kind=fail))
            print(task,key,i,flush=True)
    assert not items
    assert len(rows)==20*{A:128,TASKS[0]:96,TASKS[1]:96,TASKS[2]:72}[task]
    out=Path("audit_"+task+".json")
    out.write_text(json.dumps(dict(rows=rows,models=models),allow_nan=False))


def summarize():
    rows=[]
    models=[]
    lookup=defaultdict(dict)
    for task in TASK_LIST:
        record=read(Path("audit_"+task+".json"))
        for i in record["models"]:
            root=path_for(task,i["method"],i['seed'])
            assert (i["scores"],i["designs"])==(sha(root/"frozen.json"),sha(root/"designs.pt"))
            models.append(i)
        for r in record["rows"]:
            lookup[r["task"],r["split"],r["inputs"],r["seed"]][r["method"]]=r
            rows.append(r)
    assert len(rows)==7840 and len(lookup)==1960 and len(models)==80
    assert all(set(g)==set(ARMS) for g in lookup.values())
    save(NAME,'MODELS',models)
    save(NAME,'ROWS',rows)
    save(NAME,'FAILURES',[r for r in rows if not r["feasible"]])
    rng=np.random.default_rng(20261214)
    summaries,comparisons,pairs=[],[],[]
    for task in TASK_LIST:
        for label,expected in SIZES.items():
            if (label in ('sndlib','ieee','tokyo') and task!=A) or (task=='suite_h1' and label=='ood100'):
                continue
            cohort=[g for k,g in lookup.items() if k[:2]==(task,label)]
            assert len(cohort)==expected*5
            for m in ARMS:
                bucket=[g[m] for g in cohort]
                ok=[r for r in bucket if r["feasible"]]
                delta=np.array([100*(r["J"]/r["ref"]-1) for r in ok])
                rowsig=dict(task=task,split=label,method=m,n=len(bucket),valid=len(ok),strict=sum(r["strict"] for r in bucket),
                    nonpositive=sum(r["failure_kind"]=="nonpositive" for r in bucket),
                    material=sum(r["failure_kind"]=="material" for r in bucket),
                    physical=sum(r["failure_kind"]=="KCL" for r in bucket),
                    max_material=max(r["residual"] for r in bucket),
                    ms_median=median(1000*r["seconds"] for r in bucket),
                    score_ms_median=median(1000*r["scoring_seconds"] for r in bucket),
                    calls=median(r["physics_states"] for r in bucket),
                    repair_grads=median(r["repair_grad"] for r in bucket),
                    admm=median(r["admm"] for r in bucket))
                if len(delta):
                    rowsig.update(mean_ref_pct=delta.mean(),median_ref_pct=np.median(delta),p95_ref_pct=np.percentile(delta,95))
                summaries.append(rowsig)
                if m=='np':
                    continue
                groups=defaultdict(list)
                seeds=defaultdict(list)
                won=0
                for g in cohort:
                    a,b=g["np"],g[m]
                    x=None
                    if b["feasible"]:
                        x=math.log(a["J"]/b["J"])
                        groups[a["inputs"]].append(x)
                        seeds[a["seed"]].append(x)
                        won+=int(x<0)
                    pairs.append(dict(task=task,split=label,key=a['key'],idx=a['idx'],seed=a['seed'],
                        code=a["inputs"],method=m,common=b["feasible"],np_J=a["J"],other_J=b["J"],
                        log_ratio=x,reference=a['ref'],failure=b["failure_kind"]))
                rec=dict(task=task,split=label,other=m,n=len(cohort),common=len(ok),graphs=len(groups),wins=won)
                if groups:
                    vals=np.array([np.mean(a) for a in groups.values()])
                    ci=[None,None] if len(vals)==1 else (100*np.expm1(np.percentile(
                        rng.choice(vals,(10000,len(vals)),replace=True).mean(1),[2.5,97.5]))).tolist()
                    rec.update(geo_pct=100*np.expm1(vals.mean()),low=ci[0],high=ci[1],
                        **{f"seed{k}":100*np.expm1(np.mean(v)) for k,v in seeds.items()})
                comparisons.append(rec)
    assert len(summaries)==56 and len(pairs)==5880 and len(comparisons)==42
    save(NAME,"SUMMARY",summaries)
    save(NAME,"PAIRS",pairs)
    save(NAME,"CONTRAST",comparisons)
    Path(NAME+".json").write_text(json.dumps(dict(task_configs=gen.LINEAR_TASKS,
        chart_threshold=1.e-6,sensitivity=1.e-10,seeds=5,rows=len(rows),models=len(models),
        archive=ARCHIVE,paired_rows=len(pairs),verified_source=sha(Path(__file__)),
        sha256={f.name:sha(f) for f in Path().glob(NAME+"_*.csv")}),indent=2))
    print(NAME,len(rows),len(pairs))


if __name__=='__main__':
    if len(sys.argv)>1:
        audit(sys.argv[1])
    else:
        summarize()

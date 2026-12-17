"""Replay LP scores from saved vectors. Optional upstream checks do not require PyG."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
import torch

from experiments.baselines import lp_scores as scorer
from experiments.baselines.lp_admission import digest, violation
from experiments.baselines.lp_models import FastGD, gd_reference, raw_gd
from experiments.baselines.lp_panels import CONFIG, EVAL, OUT, LOCK, check_sources, fingerprint
from experiments.baselines.lp_train import batches, stamp


def read(name):
    with (OUT/name).open(newline="") as f:
        return list(csv.DictReader(f))


def info(name):
    return json.loads((OUT/name).read_text())


def close(a,b,tol=1e-11):
    assert abs(float(a)-float(b))<=tol,(a,b)


def check_files():
    report=info("evaluation.json")
    for f,expected in report["files"].items():
        assert digest(OUT/f)==expected,f
    assert report["script"]==digest(scorer.__file__)
    assert report["stamp"]==stamp()==info("gate.json")["stamp"]==info("cpu.json")["stamp"]
    assert report["data"]==digest(EVAL)==CONFIG["evalHash"]
    inputs=info("inputs.json")
    assert inputs["config"]==digest(LOCK) and inputs["unique"]==10400
    assert len(inputs["files"])==12 and len(set(inputs["files"].values()))==12
    for name,obj in [("script","lp_panels"),("admission","lp_admission")]:
        assert inputs[name]==digest(Path(__file__).with_name(obj+".py"))
    assert info("cpu.json")["launcher"]==digest(Path(__file__).with_name("lp_cpu.py"))
    meta=scorer.metadata()
    assert len(meta)==8
    for (task,name,seed),rec in meta.items():
        initial=info("initial.json")[f"{task}_{name}_{seed}"]
        assert initial["initial"]>initial["selected"]==min(x["valid"] for x in rec["history"])
        for i,h in enumerate(rec["history"]):
            order=np.concatenate(batches(CONFIG["train"],i,seed)).astype(np.int64)
            assert fingerprint(order)==h["order"]
    return meta


def check_readouts(data,pred):
    rows=read("lp_readouts.csv")
    assert len(rows)==2400
    seen=set()
    valid=set()
    grouped=defaultdict(list)
    for r in rows:
        t,m,s,i,mode=[r[k] for k in ("task","method","seed","i","mode")]
        key=f"{t}_{m}_{s}/{i}/{mode}"
        assert key not in seen
        seen.add(key)
        a,x,_=data[t,int(i)]
        assert r["matrix"]==fingerprint(a)
        close(r["optimum"],x.sum())
        v=pred.get(key)
        assert int(r["valid"])==int(v is not None)
        ok=False
        if v is not None:
            valid.add(key)
            assert v.shape==x.shape and np.isfinite(v).all()
            sign=1 if t=="packing" else -1
            residual=max(0,-v.min(),np.max(sign*(a@v-1)))
            close(r["cost"],v.sum())
            close(r["residual"],residual)
            ok=residual<=CONFIG["feasibility"]
            if mode=="common":
                z=pred[f"{t}_{m}_{s}/{i}/raw"].clip(min=0)
                load=a@z
                np.testing.assert_allclose(v,z/(load.max() if sign==1 else load.min()),rtol=1e-12)
            if ok:
                close(r["gap"],abs(1-v.sum()/x.sum()))
        assert int(r["ok"])==int(ok) and bool(r["gap"])==ok
        for idx in (s,"both"):
            grouped[t,m,idx,mode].append(float(r["gap"]) if ok else np.inf)
    assert valid==set(pred)
    summaries=read("lp_summary.csv")
    assert len(summaries)==len(grouped)==36
    for r in summaries:
        gaps=np.array(grouped[r["task"],r["method"],r["seed"],r["mode"]])
        ok=np.isfinite(gaps)
        assert len(gaps)==int(r["n"]) and ok.sum()==int(r["feasible"])
        if ok.any():
            close(r["mean_gap_pct"],100*gaps[ok].mean())
            close(r["median_gap_pct"],100*np.median(gaps[ok]))
        for k in (1,5,10,20):
            assert (gaps<=k/100).sum()==int(r["within"+str(k)])


@torch.no_grad()
def direct(task,label):
    """Map all learned subchannel weights back to the original scalar modules."""
    base=gd_reference(task)
    fast=FastGD(base,task=="packing")
    fast.load_state_dict(torch.load(OUT/(label+".pt"),map_location="cpu",weights_only=True))
    for layer,weights in zip(base.updates,fast.weights,strict=True):
        for j,row in enumerate(weights):
            channels=layer.x_up.xup if j<3 else layer.x_up.xupg
            for unit,w in zip(channels,row,strict=True):
                getattr(unit,f"t{j+1}").fill_(w.item())
    return base.double().eval()


@torch.no_grad()
def controls(data,pred,meta,source):
    results=[]
    for task,name,seed in meta:
        packing=task=="packing"
        label=f"{task}_{name}_{seed}"
        ref=direct(task,label) if source and name=="gd" else None
        recipe=scorer.repair_function(task,name) if source else None
        gaps=[]
        errors=[]
        last_only=author_better=author_ok=0
        for i in range(100):
            a,x,z16=data[task,i]
            raw=pred[f"{label}/{i}/raw"]
            y=pred[f"{label}/{i}/common"]
            saved=pred.get(f"{label}/{i}/author")
            if saved is not None:
                sign=1 if packing else -1
                bad=sign*(a@saved-1)>CONFIG["feasibility"]
                last_only+=int(bad[-1] and bad.sum()==1 and saved.min()>=0)
                if violation(a,saved,packing)<=CONFIG["feasibility"]:
                    author_ok+=1
                    author_better+=int(sign*(saved.sum()-z16.sum())>1e-10)
            if recipe:
                author=scorer.upstream_repair(recipe,a,raw)
                if saved is None:
                    assert author is None or not np.isfinite(author).all()
                else:
                    np.testing.assert_allclose(author,saved,rtol=1e-6,atol=1e-7)
            if ref is not None:
                true=raw_gd(ref,torch.tensor(a,dtype=torch.double),packing).numpy()
                np.testing.assert_allclose(true,raw,atol=1e-6,rtol=1e-6)
                errors.append(abs(true-raw).max())
            # Same 32 random permutations per case for all methods and seeds.
            rng=np.random.default_rng([20261217,int(packing),i])
            shuffled=np.array([rng.permutation(raw) for _ in range(32)]).clip(min=0)
            loads=shuffled@a.T
            denom=loads.max(1) if packing else loads.min(1)
            assert np.all(denom>0)
            perm=np.abs(1-shuffled.sum(1)/denom/x.sum()).mean()
            gaps.append([abs(1-y.sum()/x.sum()),perm,abs(1-z16.sum()/x.sum()),np.ptp(raw)])
        given,perm,price,spread=np.array(gaps).T
        results.append(dict(task=task,method=name,seed=seed,n=len(given),
            author_ok=author_ok,author_last_only=last_only,author_better_than_price=author_better,
            gap_pct=100*given.mean(),shuffled_pct=100*perm.mean(),
            shuffled_minus_intact_pp=100*(perm-given).mean(),price_pct=100*price.mean(),
            better_than_price=int((given+1e-10<price).sum()),raw_range_mean=spread.mean(),
            raw_exact_ties=int((spread==0).sum()),direct_max_error=max(errors) if errors else None))
    return results


def run(source=False):
    torch.set_num_threads(1)
    if source:
        check_sources()
    meta=check_files()
    data={}
    with np.load(EVAL) as f:
        for t in ("packing","covering"):
            for i in range(100):
                a,x,d,z=[f[f"{t}/{i:03d}/{suffix}"] for suffix in ("A","x","dual","z16")]
                for mat,v,packing in [(a,x,t=="packing"),(a.T,d,t!="packing"),(a,z,t=="packing")]:
                    assert violation(mat,v,packing)<=CONFIG["feasibility"]
                close(x.sum(),d.sum(),1e-8)
                data[t,i]=a,x,z
    assert len({fingerprint(a) for a,_,_ in data.values()})==200
    with np.load(OUT/"predictions.npz") as f:
        pred=dict(f)
    check_readouts(data,pred)
    return controls(data,pred,meta,source)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",action="store_true",help="Also replay pinned scalar GD-Net and author repairs.")
    args=parser.parse_args()
    rows=run(args.source)
    if args.source:
        scorer.write_csv("lp_controls.csv",rows)
        (OUT/"controls.json").write_text(json.dumps(dict(replay=digest(__file__),
            base=digest(OUT/"evaluation.json"),controls=digest(OUT/"lp_controls.csv"),
            permutations=32,seed=20261217),indent=2))
    print(json.dumps(rows,indent=2,allow_nan=False))

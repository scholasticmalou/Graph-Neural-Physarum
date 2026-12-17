"""Predeclared full-size measured stress, independent of the small-case grouping."""
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .decision_audit import GAMMA, TARGET
from .direction_gate import rates, rollout
from .equal_step import compare, match
from .measured_stress import ROOT, ARCHIVES, feasible, gains, measure, summarize
from .audit_marginal import inputs, model
from .prepare_c3 import digest
from .report_c3 import save

PROTOCOL = Path("experiments/protocols/GENFP_C4_SCALE_CHECK_2026-12-17.md")


def group(raw, k):
    # Each dummy must be used: all physical RSS values are nonpositive.
    padded = np.c_[np.where(raw==100, -1e6, raw), np.ones((len(raw), len(raw)-k))]
    i, j = linear_sum_assignment(-padded)
    keep = j<raw.shape[1]
    if (raw[i[keep], j[keep]]==100).any():
        return None
    assert keep.sum()==k
    return i[keep], j[keep]


def collect():
    path = ROOT/"input/uji.zip"
    assert digest(path)==ARCHIVES["uji"]
    with ZipFile(path) as archive, archive.open("UJIndoorLoc/trainingData.csv") as f:
        data = np.loadtxt(f,delimiter=",",skiprows=1)
    assert data.shape[0]==19937
    rng = np.random.default_rng(1731042)
    raw, ids, ap, sites, meta = [], [], [], [], []
    for building in range(3):
        rows = rng.permutation(np.flatnonzero(data[:,523]==building))
        missing = []
        for k in range(len(rows)//250):
            j = rows[k*250:(k+1)*250]
            pair = group(data[j,:520],100)
            if pair is None:
                missing.append(k)
                continue
            users, signals = pair
            p = rng.permutation(100)
            ii, jj = j[users[p]], signals[p]
            ids.append(ii)
            ap.append(jj)
            raw.append(data[np.ix_(ii,jj)])
            sites.append(building)
        used = sites.count(building)*100
        meta.append(dict(building=building, total=len(rows), remainder=len(rows)%250, unmatched=missing,
                         used=used, discarded=len(rows)-used))
    assert np.unique(ids).size==np.size(ids)
    return dict(raw=np.stack(raw),rows=np.stack(ids),columns=np.stack(ap),group=sites), meta


def depth(h, count):
    """Earliest possible under simultaneous maximal release without the L1 limit."""
    x = np.ones(h.shape[:2])
    n = x.shape[1]
    g = h.copy()
    g[:,np.arange(n),np.arange(n)] = 0.
    diag = h.diagonal(axis1=1, axis2=2)[:,:count]
    result = np.full(len(h),16)
    for t in range(16):
        q = (1.+np.einsum("bij,bj->bi",g[:,:count],x))/diag
        good = np.log2(1+x[:,:count]/q).min(1)>=TARGET-1.e-8
        result[(result==16)&good] = t
        x[:,:count] = np.minimum(x[:,:count],GAMMA*q)
        x[:,count:] = 0.
    return result


def main():
    torch.set_num_threads(1)
    parent = inputs()
    out = ROOT/"large"
    out.mkdir(parents=True,exist_ok=True)
    nets = {s:model(s,"cpu",parent) for s in (0,1)}
    lock = dict(script=digest(Path(__file__)), protocol=digest(PROTOCOL),
                parent=digest(ROOT/"wireless/lock.json"))
    (out/"lock.json").write_text(json.dumps(lock,indent=2))
    a, meta = collect()
    rows, summary, pairs = [], [], []
    for reuse in (1,2):
        h = gains(a["raw"],a["columns"],reuse)
        valid = feasible(h,50)
        initial = np.ones(h.shape[:2])
        archive = dict(**a, h=h, possible=valid)
        for arm, seed in [("stay",-1),("all",-1),("rule",-1)]+[
                (name,k) for name in ("off","shift","on") for k in (0,1)]:
            t = perf_counter()
            if arm=="stay":
                p = np.repeat(initial[:,None],16,axis=1)
            else:
                p = rollout(torch.from_numpy(h),torch.from_numpy(initial),50,nets.get(seed),arm)[0]
            elapsed = perf_counter()-t
            archive[f"{arm}_{seed}"] = p
            scores = measure(h,p,50,valid)
            ref = dict(source="large",reuse=reuse,arm=arm,seed=seed)
            summary.append(dict(**ref,feasible=valid.sum(), **summarize(scores),seconds=elapsed))
            for i in range(len(h)):
                rows.append(dict(**ref,draw=i,group=a["group"][i],feasible=int(valid[i]),
                                 **{k:v[i].item() for k,v in scores.items()}))
        y = match(initial,np.stack([archive[f"on_{s}"][:,1] for s in (0,1)]))
        r = np.stack([rates(h,x[:,None])[:,0] for x in y])
        decision = compare(r.mean(-1),(TARGET-r[:,:,:50]).clip(min=0),1e-8)
        pairs.extend(dict(source="large",reuse=reuse,draw=i,comparison=t,l1=abs(y[0,i]-1).sum(),
                          rate0=r[0,i].mean(),rate1=r[1,i].mean()) for i,t in enumerate(decision))
        np.savez_compressed(out/f"large_{reuse}.npz",**archive,equal=y)
        print(summary[-2:],flush=True)
    save(out/"cases.csv",rows)
    save(out/"summary.csv",summary)
    save(out/"pairs.csv",pairs)
    files = {f.name:digest(f) for f in out.iterdir() if f.name!="done.json"}
    (out/"done.json").write_text(json.dumps(dict(meta=meta,files=files),indent=2))


if __name__=="__main__":
    main()

"""Frozen C4 wireless pressure tests on two measured RSS fingerprint datasets."""
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from .audit_marginal import model, inputs
from .decision_audit import TARGET, direct_lp, eliminate, qos
from .direction_gate import rollout, rates
from .equal_step import compare, match
from .prepare_c3 import digest
from .report_c3 import save

ROOT = Path("archive/genfp_c4_stress_20261217")
PROTOCOL = Path("experiments/protocols/GENFP_C4_REAL_STRESS_2026-12-17.md")
ARCHIVES = {"uji":"893512b82dfd7a7c345d84195b1c8019fbca0fa0d7820ce491ce5aa45ec3782f",
            "indoor":"afb3e4f3674409642e6606e14faf4cb66edc3a8c74034839f1cee4e017c59a4e"}
TOL = 1.e-8
NOISE = -174+10*np.log10(20.e6)


def blocks(name):
    src = ROOT/"input"/(name+".zip")
    assert digest(src)==ARCHIVES[name]
    rng = np.random.default_rng(1731040 if name=="uji" else 1731041)
    groups = []
    with ZipFile(src) as data:
        if name=="uji":
            with data.open("UJIndoorLoc/validationData.csv") as f:
                a = np.loadtxt(f,delimiter=",",skiprows=1)
            rss = a[:,:520]
            assert rss.shape==(1111,520)
            for floor, building in np.unique(a[:,522:524],axis=0):
                idx = rng.permutation(np.flatnonzero((a[:,522]==floor)&(a[:,523]==building)))
                for i in range(0,len(idx)-7,8):
                    groups.append((f"{int(building)}_{int(floor)}",idx[i:i+8]))
        else:
            with data.open("wifi_localization.txt") as f:
                a = np.loadtxt(f)
            rss = a[:,:7]
            assert rss.shape==(2000,7)
            slots = [rng.permutation(np.flatnonzero(a[:,7]==c)) for c in range(1,5)]
            assert all(len(s)==500 for s in slots)
            groups = [("rooms",u) for u in np.stack(slots,axis=1)]
    assert ((rss<=0)|(rss==100)).all()
    ids, aps, groups_kept, raw = [],[],[],[]
    excluded = []
    for label, idx in groups:
        signal = rss[idx]
        _, match_col = linear_sum_assignment(np.where(signal==100,1.e6,-signal))
        if (signal[np.arange(len(idx)),match_col]==100).any():
            excluded.append(idx.tolist())
            continue
        p = rng.permutation(len(idx))
        ids.append(idx[p])
        aps.append(match_col[p])
        groups_kept.append(label)
        raw.append(rss[np.ix_(idx[p],match_col[p])])
    assert len(np.unique(ids))==np.size(ids)
    return dict(raw=np.stack(raw), rows=np.array(ids), columns=np.array(aps), group=groups_kept),dict(
        rows=len(rss),unblocked=len(rss)-sum(len(i) for _,i in groups),
        unmatchable=excluded,blocks=len(raw),used=int(np.size(ids)))


def gains(raw, columns, reuse):
    h = np.where(raw==100,0.,np.power(10.,(raw-NOISE)/10.))
    if reuse==2:
        h *= ((columns[:,:,None]-columns[:,None,:])%2==0)
    assert (h.diagonal(axis1=1,axis2=2)>0).all()
    return h


def feasible(h, count):
    answer = []
    for matrix in h:
        _, x, _ = eliminate(*qos(matrix,count))
        good = x is not None and x.max()<=1.+1e-10
        point = direct_lp(matrix,count)
        if good != (point is not None):
            raise ValueError("Failed independent feasibility check.")
        if good:
            assert rates(matrix,point[None])[0,:count].min()>=TARGET-1.e-7
        answer.append(good)
    return np.array(answer)


def measure(h, p, c, valid):
    rate = rates(h,p)
    assert np.isfinite(rate).all() and p.min()>=-1e-10 and p.max()<=1+1e-10
    assert abs(np.diff(p,axis=1)).sum(2).max()<=10+1e-10
    loss = (TARGET-rate[:,:,:c]).clip(min=0)
    served = loss<=TOL
    ok = served.all(-1)
    assert not (served[:,:-1]&~served[:,1:]).any()
    assert not ok[~valid].any()
    first = np.where(ok.any(1),ok.argmax(1),16)
    mean = rate.mean(-1)
    return dict(initial=ok[:,0],able=valid&~ok[:,0],first=first,last=ok[:,-1],
                held=ok.all(1), t7=ok[:,7],loss=loss[:,-1].mean(1),bad=(~served[:,-1]).sum(1),
                rate=mean[:,-1],start=mean[:,0],best=np.where(ok,mean,0).max(1),
                move=abs(np.diff(p,axis=1)).sum((1,2)),area=loss[:,1:].mean(-1).sum(1))


def summarize(q):
    first = q["first"][q["able"]&q["last"]]
    return dict(n=len(q["last"]),initial=q["initial"].sum(), held=q["held"].sum(),
                able=q["able"].sum(),recovered=(q["able"]&q["last"]).sum(),
                ok=q["last"].sum(), t7=q["t7"].sum(),first=np.median(first) if first.size else "",
                rate=q["rate"].mean(), gap=q["loss"].mean(), movement=q["move"].mean(),
                area=q["area"].mean(), best=q["best"][q["last"]].mean() if q["last"].any() else "")


def main():
    torch.set_num_threads(1)
    lock = inputs()
    folder = ROOT/"wireless"
    folder.mkdir(exist_ok=True)
    pin = dict(archives=ARCHIVES, protocol=digest(PROTOCOL), parents=digest(Path("held/lock.json")),
               runner=digest(Path(__file__)), evaluation=digest(Path(__file__).with_name("direction_gate.py")),
               common=digest(Path(__file__).with_name("equal_step.py")), weights={}, noise=NOISE)
    nets = {}
    for seed in (0,1):
        nets[seed] = model(seed,"cpu",lock)
        pin["weights"][seed] = digest(Path(f"distributed/credit_{seed}/last.pt"))
    index = folder/"lock.json"
    if index.exists():
        assert json.loads(index.read_text())==json.loads(json.dumps(pin))
    else:
        index.write_text(json.dumps(pin, indent=2))
    summary, cases, pairs, meta = [], [], [], {}
    for source in ARCHIVES:
        a, meta[source] = blocks(source)
        for reuse in (1,2):
            h = gains(a["raw"],a["columns"],reuse)
            size, n = h.shape[:2]
            c = n//2
            valid = feasible(h,c)
            first = np.ones((size,n))
            track = dict(**a,h=h,possible=valid)
            for arm, seed in [("stay",-1),("all",-1),("rule",-1)]+[
                    (a0,k) for a0 in ("off","shift","on") for k in (0,1)]:
                tick = time.perf_counter()
                if arm=="stay":
                    p = np.repeat(first[:,None,:],16,axis=1)
                else:
                    p = rollout(torch.from_numpy(h),torch.from_numpy(first),c,nets.get(seed),arm)[0]
                elapsed = time.perf_counter()-tick
                track[f"{arm}_{seed}"] = p
                values = measure(h,p,c,valid)
                row = dict(source=source, reuse=reuse, arm=arm, seed=seed)
                summary.append(dict(**row, feasible=valid.sum(), **summarize(values), seconds=elapsed))
                for i in range(size):
                    cases.append(dict(**row, draw=i, group=a["group"][i], feasible=int(valid[i]),
                                      **{k:v[i].item() for k,v in values.items()}))
            equal = match(first,np.stack([track[f"on_{k}"][:,1] for k in (0,1)]))
            rr = np.stack([rates(h,x[:,None])[:,0] for x in equal])
            typ = compare(rr.mean(-1),(TARGET-rr[:,:,:c]).clip(min=0),TOL)
            pairs.extend(dict(source=source,reuse=reuse,draw=i,comparison=t,
                              l1=abs(equal[0,i]-first[i]).sum(),rate0=rr[0,i].mean(),
                              rate1=rr[1,i].mean()) for i,t in enumerate(typ))
            np.savez_compressed(folder/f"{source}_{reuse}.npz", **track, equal=equal)
            print(summary[-2:],flush=True)
    save(folder/"summary.csv",summary)
    save(folder/"cases.csv",cases)
    save(folder/"pairs.csv",pairs)
    files = {p.name:digest(p) for p in folder.iterdir() if p.name!="done.json"}
    (folder/"done.json").write_text(json.dumps(dict(files=files, meta=meta),indent=2))


if __name__=="__main__":
    main()

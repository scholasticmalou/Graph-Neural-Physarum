"""Post hoc control: same projection with a reserved verification and paid prefixes."""
import json
from time import perf_counter

import numpy as np
import torch

from experiments.coordination.wireless_external import OUT, ORIGIN, sha, score, panel, write
from experiments.coordination.wireless_compare import load,returns,table,paired,TOL
from experiments.coordination.wireless_pinet import project,geometry


def audit():
    torch.set_num_threads(1)
    full,ok=panel("fresh")
    h=full[ok]
    with np.load(ORIGIN/"held/draws.npz") as f:
        select=f["stage"]==0
    d=load("reused")
    a=load("admm")
    pi=load("projection")
    # 15 verified points including the initial state, then one projection verification.
    arms={"admm":(a["power"][ok,13],a["values"][ok,:15])}
    base=ORIGIN/"held/fresh"
    manifest=json.loads((base/"done.json").read_text())
    for s in (0,1):
        for arm in ("credit","relay"):
            fn=base/f"{arm}_{s}.npz"
            assert sha(fn)==manifest["files"][fn.name]
            with np.load(fn) as f:
                raw=f["power"][select][ok,14]
            arms[arm+str(s)]=(raw,d[arm+str(s)][ok,:15])
    samples={}
    readings=[]
    all_points={}
    start=perf_counter()
    c,b=geometry(torch.from_numpy(h))
    prep=perf_counter()-start
    for tag,(raw,history) in arms.items():
        np.testing.assert_allclose(score(h,raw[:,None])[:,0],history[:,14],rtol=1e-10,atol=1e-10)
        tick=perf_counter()
        x,kkt=project(torch.from_numpy(raw),c,b)
        x=x.numpy()
        last=score(h,x[:,None])
        duration=perf_counter()-tick
        full_score=np.concatenate([history,last],1)
        val,at=returns(full_score,16)
        samples[tag]=val
        all_points[tag]=x
        readings.append(dict(arm=tag,before_ok=(history[:,14,2]<=TOL).sum(),
            after_ok=(last[:,0,2]<=TOL).sum(),retained=np.isfinite(val).sum(),
            best_from_repair=(at==16).sum(),mean_l1=abs(x-raw).sum(1).mean(),
            median_l1=np.median(abs(x-raw).sum(1)),rate_before=history[:,14,0].mean(),
            rate_projected=last[:,0,0].mean(),rate_best=np.nanmean(val),
            over3=(val>=3).sum(),over325=(val>=3.25).sum(),sec=duration,
            kkt_max=kkt[:,:4].max()))
    for i in (0,1):
        s=score(h,pi[f"qp_{i}"][:,None])
        samples[f"qp{i}"]=returns(s,1)[0]
    comparisons=[]
    ids=np.arange(len(h))
    w=np.random.default_rng(741).multinomial(len(h),np.full(len(h),1/len(h)),5000)
    for i in (0,1):
        for other in ("admm",f"qp{i}",f"credit{i}"):
            tag=f"relay{i}"
            comparisons.append(paired(16,tag,other,samples[tag],samples[other],ids,w))
    sensitivity=[]
    for idx in (15,50):
        gap=a["values"][ok,idx,2]
        sensitivity.append(dict(bcd=idx,median_max_short=np.median(gap),q90=np.percentile(gap,90),
             **{str(e):int((gap<=e).sum()) for e in (1e-8,1e-6,1e-4,1e-3,1e-2,.05)}))
    table("repair",readings)
    table("repair_pairs",comparisons)
    table("shortfall",sensitivity)
    write("repair_audit",dict(**all_points,rates=np.stack(list(samples.values()))),
        dict(order=list(samples),geometry_s=prep,projection=sha(__file__.replace("repair_audit","pinet"))),__file__)
    for row in readings:
        print(row["arm"],row["after_ok"],row["rate_best"],row["median_l1"])
    print(sensitivity)


if __name__=="__main__":
    audit()

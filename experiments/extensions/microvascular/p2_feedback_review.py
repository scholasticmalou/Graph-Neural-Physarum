"""Independent fixed-point, first-alarm and frozen-onset audit from the X24 arrays."""
from pathlib import Path
import csv
import hashlib
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HOME = ROOT/"archive/micro_feedback_transfer_20261216"
STEM = "GENFP_MICRO_FEEDBACK_TRANSFER_2026-12-16"
REPORT = HOME/"report"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def export(label,items):
    with (REPORT/f"{STEM}_{label}.csv").open("w",newline="",encoding="utf8") as f:
        w = csv.DictWriter(f,fieldnames=list(items[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(items)


def review(home=HOME,report=REPORT,stem=STEM):
    summary = json.loads((home/"release/complete.json").read_bytes())
    with (report/f"{stem}_PATHS.csv").open(encoding="utf8") as f:
        rows = {(r["arm"],r["seed"],r["batch"],r["side"],int(r["j"])):r for r in csv.DictReader(f)}
    count = 0
    index = {}
    for key,sig in summary["jobs"].items():
        path=home/f"release/{key}.json"
        assert digest(path)==sig
        meta=json.loads(path.read_bytes())
        arm=meta["policy"]
        method="joint" if arm=="ref" else arm
        seed=str(meta["seed"])
        assert digest(path.with_suffix(".npz"))==meta["hash"]
        with np.load(path.with_suffix(".npz")) as arrays:
            for block,info in meta["fields"].items():
                def take(k):
                    return arrays[block+"/"+k]
                batch,side=block.rsplit("_",1)
                o,p=take("gap_t")<=1e-6,take("power_t")
                assert np.array_equal(o,take("ok"))
                index[method,seed,block] = (o,p,take("alpha"),take("theta"),
                  take("original_alpha"),take("mechanical") if block+"/mechanical" in arrays else None)
                for j in range(info["n"]):
                    r=rows[method,seed,batch,side,j]
                    assert r["states"]=="".join(map(str,o[:,j].astype(int)))
                    assert int(r["first"])==next((i for i,a in enumerate(o[:,j]) if a),16)
                    assert int(r["held"])==int(o[:,j].any() and np.all(np.diff(o[:,j].astype(int))>=0))
                    assert int(r["exit"])==next((i for i in range(1,16) if o[i-1,j] and not o[i,j]),0)
                    for t in (1,15):
                        assert int(r["T"+str(t)])==int(o[t,j] and p[t,j]/p[0,j]<1-1e-8)
                    assert abs(float(r["power"])/p[-1,j]-1)<1.e-10
                    count+=1
    assert count==summary["rows"]==894*len(summary["arms"])
    print("Verified",count,"trajectories")
    return index


def brakes(index,ref="joint",test="brake"):
    steps = []
    for (arm,seed,block),(served,p,alpha,theta,raw,m) in index.items():
        if arm!=test:
            continue
        o,q,r,t,_,_ = index[ref,seed,block]
        batch,side=block.rsplit("_",1)
        fired=alpha<raw
        assert np.array_equal(fired,served[:-1] & (m<0))
        ratio=alpha/raw
        grid=[1.,.875,.75,.625,.5,.375,.25,.125,.0625,0.]
        assert np.min(abs(ratio[:,:,None]-np.array(grid)),axis=2).max()<1e-10
        for j in range(fired.shape[1]):
            fire=np.flatnonzero(fired[:,j])
            first=fire[0] if len(fire) else 15
            until=min(15,first+1)
            np.testing.assert_allclose(p[:first+1,j],q[:first+1,j],atol=1e-10,rtol=1e-10)
            np.testing.assert_allclose(theta[:until,j],t[:until,j],atol=1e-10,rtol=1e-10)
            np.testing.assert_allclose(raw[:until,j],r[:until,j],atol=1e-10,rtol=1e-10)
            for k in fire:
                steps.append(dict(batch=batch,side=side,seed=seed,j=j,t=k+1,first=int(k==first),
                                  scale=ratio[k,j],hold=int(alpha[k,j]==0),ok=int(served[k+1,j]),
                                  gain=1-p[k+1,j]/p[k,j],
                                  raw_ok=int(o[k+1,j]) if k==first else "",
                                  raw_gain=1-q[k+1,j]/q[k,j] if k==first else ""))
    for side in ("D","N","event"):
        s=[r for r in steps if r["side"]==side]
        f=[r for r in s if r["first"]]
        print(side,len(s),"holds",sum(x["hold"] for x in s),"first",len(f),
              "unsafe",sum(1-r["raw_ok"] for r in f),
              "rescued",sum(r["ok"] and not r["raw_ok"] for r in f),
              "harm",sum(r["raw_ok"] and not r["ok"] for r in f))
    return steps


def onset():
    cert = json.loads((HOME/"onset/complete.json").read_bytes())
    assert cert["parent"]==digest(HOME/"release/complete.json")
    assert cert["script"]==digest(Path(__file__).with_name("p2_feedback_onset.py"))
    path = HOME/"onset/onset.csv"
    assert cert["csv"]==digest(path)
    with path.open() as fp:
        data = list(csv.DictReader(fp))
    assert len(data)==896
    rows = []
    for case in ("00","01","10","11"):
        for seed in ("all","0","1"):
            for panel in ("all","legacy","42","150","300"):
                part = [r for r in data if r["variant"]==case and seed in ("all",r["seed"]) and
                        panel in ("all",r["batch"] if r["batch"].isdigit() else "legacy")]
                mean = lambda k:float(np.mean([float(r[k]) for r in part]))
                change = lambda r:float(r["gain"])>1.e-8 and float(r["margin"])>=0
                orig = lambda r:float(r["old_gain"])>1.e-8
                rows.append(dict(variant=case,seed=seed,panel=panel,n=len(part),
                                 win=sum(change(r) for r in part),
                                 descent=sum(float(r["slope"])<0 for r in part),
                                 disagreed=sum((float(r["slope"])<0)!=change(r) for r in part),
                                 plus=sum(change(r) and not orig(r) for r in part),
                                 minus=sum(orig(r) and not change(r) for r in part),
                                 cost_pct=-100*mean("gain"),move_pct=100*mean("tv"),
                                 credit_weight_tv=mean("weight_tv")))
    export("ONSET",rows)


if __name__=="__main__":
    index = review()
    export("BRAKE",brakes(index))
    onset()

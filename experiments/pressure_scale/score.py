"""Independent checks and paired decision on E12. Only needs NumPy and P1d tables."""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import json
import math
import sys
import numpy as np

ROOT = Path(sys.argv[1]).resolve()
REF = Path(sys.argv[2]).resolve()
OUT = Path(sys.argv[4]).resolve()
sys.path.insert(0, str(Path(sys.argv[3]).resolve()))
import summarize as base

ARMS = ("plain0","plainB","sec0","secB")
read, sha = base.read, base.sha
base.DEST = OUT
TOL = 1.e-4


def reference(name, expected):
    path = REF/name
    assert sha(path) == expected
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def packets(group):
    meta = read(ROOT/(group+".json"))
    assert sha(ROOT/"sealed.json") == meta["stamp"]["sealed.json"]
    assert len(meta["files"]) == (1200 if group=="runs" else 128)
    for filename, h in meta["files"].items():
        path = ROOT/group/filename
        assert sha(path)==h
        yield path, meta["stamp"]


def gradients():
    old = reference("grad.csv","223058e92e1ad5970ebd5e83af3a5982b9dd41382dd5e1f99fdee495453777a4")
    records = []
    def entry(arm, seed, idx, stage, task, head, p, e, cos):
        records.append(dict(arm=arm,seed=int(seed),index=int(idx),stage=stage,task=task,head=int(head),
                            pressure=float(p),eff=float(e),cos=float(cos) if cos is not None and cos!="" else None))
    for row in old:
        if row["checkpoint"] in ("init","p0"):
            entry(row["arm"],row["seed"],row["index"],row["checkpoint"],row["task"],row["head"],
                  row["absolute"],row["eff"],row["absolute_eff"])
    clocks = Counter()
    for path,stamp in packets("grads"):
        g=read(path)
        assert g["stamp"]==stamp and g["state"]==seal["runs"][g["arm"]+str(g["seed"])]["state"]
        clocks.update(g["meters"])
        entry(g["arm"],g["seed"],g["index"],"scale",g["task"],g["head"],
              g["norms"]["absolute"],g["norms"]["eff"],g["comparisons"]["absolute"]["eff"])
    assert len(records)==384
    output = {}
    for arm in ("plain","sec"):
        for head in (0,1):
            for stage in ("init","p0","scale"):
                sub=[r for r in records if r["arm"]==arm and r["stage"]==stage and r["head"]==head]
                assert len({(r["seed"],r["index"]) for r in sub})==32
                for w in (1.,.25):
                    p=np.array([r["pressure"] for r in sub])*w
                    e=np.array([r["eff"] for r in sub])
                    cos=np.array([r["cos"] or 0 for r in sub])
                    output[f"{arm}/{head}/{stage}/{w}"]=dict(
                        ratio=float(np.linalg.norm(p)/np.linalg.norm(e)) if e.any() else None,
                        opposes_eff=int((p*cos < -e).sum()), opposes_service=int((e*cos < -p).sum()),
                        active=int((p>0).sum()),pressure_rms=float(np.mean(p*p)**.5),eff_rms=float(np.mean(e*e)**.5))
    base.table("grad.csv",records)
    return dict(slices=output,calls=dict(clocks))


def key(r):
    return r["key"],int(r["head"]),int(r["seed"])


def controls():
    prior = reference("paths.csv","4db2fc05b854bef777fbf0966382b9049e1d6db7c0c48549bfca9bae2a68cf11")
    pairs = defaultdict(dict)
    for r in prior:
        if r["arm"] in ARMS:
            for k in ("start","power","area","p3"):
                r[k]=float(r[k])
            for k in ("held","ok","t3","maintained3","saved3","t1"):
                r[k]=int(r[k])
            pairs[r["task"],r["arm"]][key(r)]=r
    return pairs


def checked(z, arm):
    x,y,choice,pred = (z[k] for k in ("x","offer","choice","pred"))
    assert np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(z["room"]).all()
    assert np.max(abs(x.sum(-1)-1)) < 1.e-10
    eligible=(z["room"][:-1].min(-1)>=-TOL) & arm.endswith("B")
    assert np.array_equal(np.isfinite(pred[...,0]),eligible)
    assert np.array_equal(np.isfinite(pred[...,1:3]),pred[...,:2] < -TOL)
    assert np.isnan(pred[...,3]).all()
    code=np.where(pred[...,0]<-TOL, np.where(pred[...,1]>=-TOL,2,np.where(pred[...,2]>=-TOL,3,0)),1)
    assert np.array_equal(choice,code)
    alpha=np.array([0,1,.5,.25])[code][...,None]
    np.testing.assert_allclose(x[1:],x[:-1]+alpha*(y-x[:-1]),atol=1.e-14,rtol=0)
    return json.loads(str(z["ledger"]))


def paths():
    clocks = defaultdict(Counter)
    records, alerts, misses = [], [], []
    for path, stamp in packets("runs"):
        i, task, sd, arm = path.stem.split("_")
        with np.load(path) as f:
            z = dict(f)
        assert json.loads(str(z["stamp"]))==stamp
        clocks[arm].update(checked(z,arm))
        for j,k in enumerate(z["keys"]):
            meta=dict(key=str(k),tag=str(z["tag"]),size=str(z["split"]).split("_")[-1],
                      panel=int(i),offset=j,head=int(z["head"]),task=task,seed=int(sd))
            r, ev=base.trajectory(meta,arm,z,j)
            r.update(w1=float(z["w1"][j]),w1_ok=int(z["w1_ok"][j]))
            ok = np.flatnonzero(np.array(list(r["states"][1:]),int)) + 1
            best = int(ok[z["power"][ok,j].argmin()]) if ok.size else -1
            r.update(best_t=best,best_kw=float(z["power"][best,j]) if best>0 else None)
            records.append(r)
            alerts.extend(v for v in ev if v["choice"]!=1)
            misses.extend(v for v in ev if v["failed"])
        if arm.endswith("B"):
            with np.load(path.with_name(f"{i}_{task}_{sd}_{arm[:-1]}0.npz")) as ctrl:
                before = np.concatenate((np.ones((1,len(z["keys"])),bool),np.logical_and.accumulate(z["choice"]==1,0)))
                np.testing.assert_allclose(z["x"][before],ctrl["x"][before],rtol=0,atol=1.e-11)
                np.testing.assert_allclose(z["room"][before],ctrl["room"][before],rtol=0,atol=1.e-7)
    assert len(records)==9600
    base.table("paths.csv", records)
    base.table("alerts.csv", alerts)
    if misses:
        base.table("misses.csv", misses)
    cost={}
    for arm,c in clocks.items():
        assert (c["run_nominal_calls"],c["prefix_nominal_calls"],c["terminal_total_calls"])==(4500,1000,300)
        assert c["run_other_calls"]+c["prefix_other_calls"]==2750
        assert c["systems_0"]==2*sum(r["eligible"] for r in records if r["arm"]==arm and arm.endswith("B"))
        assert c["systems_1"]==2*sum(r["warnings"] for r in records if r["arm"]==arm)
        cost[arm]=dict(raw=dict(c),linear=c["run_native_sec_systems"]+sum(c[f"systems_{k}"] for k in range(3)),
                       ms=1000*(c["original_seconds"]+c["guard_seconds"])/36000)
    return records,cost


def nominal(rows, old):
    out={}
    for arm in ARMS:
        data=[r for r in rows if r["task"]=="nominal" and r["arm"]==arm]
        assert all(r["w1_ok"] for r in data)
        for k in ("id","ood"):
            for h in (0,1):
                sub=[r for r in data if r["size"]==k and r["head"]==h]
                for label in ("p0","scale"):
                    pairs=[(r,old["nominal",arm][key(r)] if label=="p0" else r) for r in sub]
                    z=np.array([v["power"]/r["w1"] for r,v in pairs if v["ok"]])
                    out[f"{arm}/{k}{h}/{label}"]=dict(n=len(z),mean=float(100*np.expm1(np.log(z).mean())),
                        median=float(100*np.median(z-1)),p95=float(100*np.quantile(z-1,.95)),above10=int((z>1.1).sum()))
    return out


def score(rows):
    old=controls()
    groups={}
    for task in ("nominal","tight","wide"):
        data=[r for r in rows if r["task"]==task]
        pairs={a:{key(r):r for r in data if r["arm"]==a} for a in ARMS}
        for arm, tab in pairs.items():
            assert len(tab)==800
            for k,r in tab.items():
                assert r["first"]==pairs[arm[:-1]+"0"][k]["first"]
                assert r["start"]==old[task,arm][k]["start"]
        slices={"all":data}
        for field in ("head","seed","tag","size"):
            for v in sorted({r[field] for r in data}):
                slices[field+str(v)]=[r for r in data if r[field]==v]
        totals={k:{a:base.totals([r for r in sub if r["arm"]==a]) for a in ARMS} for k,sub in slices.items()}
        compare={a:base.compare(old[task,a],pairs[a]) for a in ARMS}
        for a,b in (("plain0","sec0"),("plainB","secB"),("plain0","plainB"),("sec0","secB")):
            compare[a+"_"+b]=base.compare(pairs[a],pairs[b])
        groups[task]=dict(slices=totals,paired=compare)
    nom=nominal(rows,old)
    prev=[nom["sec0/"+k+"1/p0"] for k in ("id","ood")]
    now=[nom["sec0/"+k+"1/scale"] for k in ("id","ood")]
    assert sum(r["above10"] for r in prev)==62
    d=groups["wide"]["slices"]["all"]
    sec,plain=d["secB"],d["plainB"]
    service=groups["nominal"]["slices"]["all"]["sec0"]["held"]==800
    means=all(r["mean"]<=2 for r in now)
    tail=all(y["mean"]<=x["mean"] and y["p95"]<=.8*x["p95"] for x,y in zip(prev,now)) and sum(r["above10"] for r in now)<=49
    wide=d["sec0"]["ok"]>=700 and sec["ok"]>=785 and sec["t1"]>plain["t1"] and sec["area"]<plain["area"]
    gate=dict(service=service,means=means,tail=tail,wide=wide,transfer=service and (means or tail) and wide)
    return dict(groups=groups,nominal=nom,gate=gate)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    seal=read(ROOT/"sealed.json")
    rows,cost=paths()
    data=score(rows)
    data.update(cost=cost,gradients=gradients(),sources={f.name:sha(f) for f in
                (ROOT/"sealed.json", ROOT/"runs.json", ROOT/"grads.json", Path(__file__),Path(base.__file__))})
    with (OUT/"result.json").open("x") as f:
        json.dump(data,f,indent=1,allow_nan=False)
    print(data["gate"])
    for arm,r in data["groups"]["wide"]["slices"]["all"].items():
        print(arm,r["t1"],r["held"],r["ok"],r["area"])
    print({k:v for k,v in data["nominal"].items() if k.startswith("sec0")})

"""Local audit from raw pressures and material traces; no optimizer or hydraulic solve."""
from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import numpy as np

WS=Path(__file__).resolve().parents[2]
ROOT=WS/"archive/pressure_scale_20261214"
P0=WS/"archive/absolute_service_20261214"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    seal=read(ROOT/"sealed.json")
    result=read(ROOT/"report/result.json")
    assert result["sources"]["sealed.json"]==sha(ROOT/"sealed.json")
    assert seal["gate"]["verified"] and read(ROOT/"gate_cuda.json")["hashes"]==seal["gate"]["hashes"]
    initial=read(P0/"sealed.json")["runs"]
    for label,meta in seal["runs"].items():
        assert meta["weights"]==sha(ROOT/label/"e12.pt")
        assert meta["history"]==sha(ROOT/label/"history.json")
        assert meta["initial"]==initial[label]["initial"]
        old=read(P0/label/"history.json")
        new=read(ROOT/label/"history.json")
        assert len(old)==len(new)==192
        for x,y in zip(old,new,strict=True):
            assert all(x[k]==y[k] for k in ("step","ids","nom","head","task","rate"))
        assert new[0]["loss"]==[old[0]["loss"][0]*.25,*old[0]["loss"][1:]]
        assert [meta["calls"][k] for k in ("nominal_calls","other_calls","n1_calls")]==[7104,3360,0]
    with (ROOT/"report/paths.csv").open(encoding="utf-8") as f:
        rows={(int(r["panel"]),r["task"],int(r["seed"]),r["arm"],int(r["offset"])):r for r in csv.DictReader(f)}
    assert len(rows)==9600
    groups=defaultdict(list)
    for name,sig in sorted(read(ROOT/"runs.json")["files"].items()):
        path=ROOT/"runs"/name
        assert sig==sha(path)
        i,task,s,arm=path.stem.split("_")
        with np.load(path) as z:
            margin=np.where(z["target"][None],z["room"],np.inf).min(-1)
            passed=margin>=-1.e-4
            act=z["choice"]
            x=z["x"]
            offer=z["offer"]
            price=z["power"]
            pre=z["pred"]
            assert np.isfinite(margin).all()
            assert np.array_equal(np.isfinite(pre[...,0]),passed[:-1] & (arm[-1]=="B"))
            assert np.array_equal(np.isfinite(pre[...,1:3]),pre[...,:2]<-1.e-4)
            assert np.isnan(pre[...,3]).all()
            level=(pre[...,0]<-1.e-4).astype(int)+(pre[...,1]<-1.e-4)+(pre[...,2]<-1.e-4)
            assert np.array_equal(act,(1+level)%4)
            k=np.choose(level,[1.,.5,.25,0.])[...,None]
            np.testing.assert_allclose(x[1:], (1-k)*x[:-1]+k*offer,atol=1.e-13,rtol=0)
        for j,p in enumerate(passed.T):
            r=rows.pop((int(i),task,int(s),arm,j))
            visits=np.flatnonzero(p)
            first=int(visits.min()) if len(visits) else -1
            assert int(r["first"])==first and int(r["held"])==int(first>=0 and p[first:].all())
            if arm.endswith("0"):
                # B has no effect before the first entry.
                assert rows[int(i),task,int(s),arm[:-1]+"B",j]["first"]==r["first"]
            assert r["states"]=="".join(str(int(v)) for v in p)
            assert float(r["power"])==price[-1,j]
            area=np.maximum(0.,-margin[1:,j]).sum()
            assert abs(area-float(r["area"]))<1.e-9
            groups[task,arm].append((p[1],p[-1],area))
    assert not rows
    for (task,arm),data in groups.items():
        agg=result["groups"][task]["slices"]["all"][arm]
        t1,final,area=np.array(data).sum(0)
        assert t1==agg["t1"] and final==agg["ok"] and abs(area/800-agg["area"])<1.e-8
    checks=read(ROOT/"grads.json")["files"]
    assert len(checks)==128
    for f,h in checks.items():
        path=ROOT/"grads"/f
        g=read(path)
        assert h==sha(path) and g["state"]==seal["runs"][g["arm"]+str(g["seed"])]["state"]
    print("PASS: 768 updates; 9,600 trajectories; 144,000 actions; 128 matched gradient batches.",result["gate"])


if __name__=="__main__":
    verify()

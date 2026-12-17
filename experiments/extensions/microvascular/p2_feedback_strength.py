"""Read archived active-side score spread, without recomputing any equilibrium."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import hashlib
import json

import numpy as np

ROOT = Path(__file__).resolve().parent
DEST = ROOT/"strength"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(key):
    name,tag,digest=key
    path = ROOT/f"fields/{name}_{tag}.npz"
    assert sha(path)==digest
    arm = name.split("_")[0][:-1]
    seed = name.split("_")[0][-1]
    batch,side = tag.rsplit("_",1)
    with np.load(path) as z:
        rank,change,features,cap = (z[k] for k in ("rank","change","features","tgt"))
        s,f,w = (z[k] for k in ("source","full","weight"))
        credit = z["credit"]
        score = credit/np.where(f!=s,abs(f-s),1.)
    worst = np.min(np.where(cap,features[...,[0,2,3]].min(-1),np.inf),-1)
    x = np.logaddexp(0.,-features[...,[0,2,3]].min(-1)/.02)
    demand = np.where(cap,x,0.).sum(-1)
    rows = []
    for sign in (-1,1):
        amount = np.maximum(sign*(f-s),0)
        vol = amount.sum(-1)
        a = amount / np.where(vol>0,vol,1.)[...,None]
        def spread(v):
            return np.sqrt((a*(v-(a*v).sum(-1,keepdims=True))**2).sum(-1))
        physical,neural,final,raw = map(spread,(rank,change,rank+change,score))
        np.testing.assert_allclose(physical,10*raw/np.hypot(raw,1.e-8),atol=1.e-7,rtol=1.e-8)
        for t,i in zip(*np.where(vol>0)):
            rows.append(dict(arm=arm,seed=seed,batch=batch,side=side,j=i,t=t,sign=sign,
                           min_margin=worst[t,i],total_urgency=demand[t,i],weight=w[t,i].max(),
                           raw=raw[t,i],rank=physical[t,i],change=neural[t,i],final=final[t,i]))
    return rows


if __name__=="__main__":
    proof=ROOT/"release/complete.json"
    assert sha(proof)=="e5c3f751c0728def151fb202be5aed94f8ebebf6820bc17995afec5155a6f372"
    jobs=[]
    for name,h in json.loads(proof.read_bytes())["jobs"].items():
        if name.startswith(("ref","both")):
            file=ROOT/f"release/{name}.json"
            assert sha(file)==h
            for tag,item in json.loads(file.read_bytes())["fields"].items():
                jobs.append((name,tag,item["raw"]))
    with ProcessPoolExecutor(4) as pool:
        rows=sum(pool.map(measure,jobs),[])
    DEST.mkdir(exist_ok=False)
    path=DEST/"strength.csv"
    with path.open("x",encoding="utf8",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    lock=dict(script=sha(Path(__file__)),csv=sha(path),parent=sha(proof),n=len(rows))
    (DEST/"complete.json").write_text(json.dumps(lock,indent=2))
    print(lock)
    for arm in ("ref","both"):
        for side in ("D","N","event"):
            part=[r for r in rows if r["arm"]==arm and r["t"]==0 and r["side"]==side]
            print(arm,side,len(part),sum(r["min_margin"]>.02 for r in part),
                  [round(float(np.median([r[k] for r in part])),9) for k in
                   ("min_margin","total_urgency","rank","change","weight")])

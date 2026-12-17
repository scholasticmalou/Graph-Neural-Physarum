"""Exploratory paired difference of Path versus Near improvements, by backbone regime."""
from pathlib import Path
import sys
import csv
import numpy as np

folder=Path(__file__).resolve().parents[3]/"archive/micro_dual_path_20261215"
source,dest=map(Path,sys.argv[1:])
tag="GENFP_MICRO_DUAL_PATH_2026-12-15"
def load(name):
    with (source/(tag+"_"+name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


rows=[]
for metric,records in (("held",[r for r in load("PATHS") if r["panel"]=="event"]),("T15",load("PAIRS"))):
    for split in ("legacy","42","150","300"):
        panel=[r for r in records if r["split"]==split]
        graphs=sorted({r["graph"] for r in panel})
        n=len(graphs)
        keys={(r["arm"],r["seed"],r["batch"],r["j"]):r for r in panel}
        weights=np.random.default_rng(1214).multinomial(n,[1/n]*n,size=5000)
        for s in ("0","1","all"):
            arr=np.zeros((n,3))
            for r in panel:
                if r["arm"]!="base" or s not in ("all",r["seed"]):
                    continue
                def gap(k):
                    pair=[keys[a,r["seed"],r["batch"],r["j"]] for a in (k+"_path",k+"_near")]
                    assert all(x["graph"]==r["graph"] for x in pair)
                    return int(pair[0][metric])-int(pair[1][metric])
                arr[graphs.index(r["graph"])]+=[gap("f"),gap("l"),1]
            f,l,d=arr.sum(0)
            assert d>0
            w=weights@arr
            delta=100*(w[:,1]-w[:,0])/w[:,2]
            low,high=np.quantile(delta,[.025,.975])
            rows.append(dict(split=split,metric=metric,seed=s,n=int(d),frozen_count=int(f),live_count=int(l),
                             frozen_pp=100*f/d,live_pp=100*l/d,interaction_pp=100*(l-f)/d,lo=low,hi=high))
path=dest/(tag+"_INTERACTION.csv")
with path.open("x",encoding="utf8",newline="") as fp:
    w=csv.DictWriter(fp,fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
for r in rows:
    if r["seed"]=="all":
        print(r["split"],r["metric"],[round(float(r[k]),2) for k in ("frozen_pp","live_pp","interaction_pp","lo","hi")])

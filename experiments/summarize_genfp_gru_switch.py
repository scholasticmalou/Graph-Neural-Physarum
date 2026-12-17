"""Summarize GRU switch diagnostics, clustering candidate events by topology."""

import json
import math
from pathlib import Path
from statistics import fmean,median

import numpy as np


def cluster(rows,values):
    by={}
    for r,v in zip(rows,values,strict=True):
        if v is None:
            continue
        k=r["key"].split("_")
        by.setdefault((k[0],k[2]) if k[0]!="L" else (k[1],k[2]),[]).append(v)
    if not by:
        return None
    size=np.array([len(x) for x in by.values()])
    val=np.array([sum(x) for x in by.values()])
    ix=np.random.default_rng(19426).integers(0,len(size),(5000,len(size)))
    return {"mean":float(val.sum()/size.sum()),"n":int(size.sum()),"graphs":len(size),
            "ci":np.quantile(val[ix].sum(1)/size[ix].sum(1),[.025,.975]).tolist()}


def summarize(rows,water):
    out={"n":len(rows),"arms":{},"matched":{}}
    def paired(pairs):
        logs=[math.log(b[0]/a[0]) for a,b in pairs]
        v=cluster(rows,logs)
        r={"cost_pct":100*math.expm1(v["mean"]),"ci":[100*math.expm1(w) for w in v["ci"]],
           "keep_wins":sum(w>1e-10 for w in logs),"other_wins":sum(w< -1e-10 for w in logs)}
        if water:
            aok=[a[1]<=1e-6 for a,b in pairs]
            bok=[b[1]<=1e-6 for a,b in pairs]
            d=cluster(rows,[math.log(b[2]/a[2]) if x and y else None
                           for (a,b),x,y in zip(pairs,aok,bok,strict=True)])
            r.update(keep_ok=sum(aok),other_ok=sum(bok),
                     only_keep=sum(x and not y for x,y in zip(aok,bok)),
                     only_other=sum(y and not x for x,y in zip(aok,bok)),
                     ok_diff=cluster(rows,[int(y)-int(x) for x,y in zip(aok,bok)]),
                     deficit=[fmean(p[i][1] for p in pairs) for i in (0,1)],
                     deficit_diff=cluster(rows,[b[1]-a[1] for a,b in pairs]),
                     common_diss_pct=100*math.expm1(d["mean"]) if d else None)
        return r
    for arm in rows[0]["raw"]:
        out["arms"][arm]={"median_tv":median(r["raw"][arm][0] for r in rows),
                         **paired([(r["raw"]["keep"][1:],r["raw"][arm][1:]) for r in rows])}
    for arm in rows[0]["matched"]:
        out["matched"][arm]={"median_tv":median(r["matched"][arm][0] for r in rows),
                             **paired([r["matched"][arm][1:] for r in rows])}
    def avg(items):
        return {"n":len(items),**{k:fmean(x[k] for x in items) for k in items[0]}}
    out["previous"]=avg([r["previous"] for r in rows])
    out["gates"]=[avg([r["steps"][t] for r in rows if len(r["steps"])>t])
                  for t in range(max(len(r["steps"]) for r in rows))]
    same=[r for r in rows if len(r["steps"])==5]
    if same:
        out["five_step_subset"]=[avg([r["steps"][t] for r in same]) for t in range(5)]
    out["common_vs_reset"]={}
    for arm in ("keep","mean","residual","copy_only","no_copy"):
        out["common_vs_reset"][arm]=paired([(r["common"]["reset"][1:],r["common"][arm][1:]) for r in rows])
    out["alignment_bins"]=[]
    for lower,upper in ((-1.01,0.),(0.,.5),(.5,.9),(.9,1.01)):
        sub=[r for r in rows if lower<=r["steps"][0]["carry_write_cos"]<upper]
        if not sub:
            continue
        pairs=[r["matched"]["reset"][1:] for r in sub]
        out["alignment_bins"].append({"interval":[lower,upper],"n":len(pairs),
                   "reset_cost_wins":sum(a[0]>b[0] for a,b in pairs),
                   "reset_net_recoveries":sum(int(b[1]<=1e-6)-int(a[1]<=1e-6) for a,b in pairs) if water else None})
    out["by_seed"]={}
    for s in (0,1):
        a=[r for r in rows if r["seed"]==s]
        out["by_seed"][s]={"n":len(a),"first":avg([r["steps"][0] for r in a]),
            "reset_wins":sum(r["matched"]["reset"][1][0]>r["matched"]["reset"][2][0] for r in a),
            "pass_keep_reset":[sum(r["matched"]["reset"][i][1]<=1e-6 for r in a) for i in (1,2)]
            if water else None}
    return out


def main():
    groups={}
    for path in sorted(Path("out").glob("*.json")):
        common=json.loads((Path("common")/path.name).read_text())
        for r,c in zip(json.loads(path.read_text()),common,strict=True):
            assert all(r.get(k)==c.get(k) for k in ("key","seed","pipe","group","start"))
            assert all(r["raw"][k]==c["raw"][k] for k in ("keep","reset"))
            r["common"]=c["common"]
            k=r["key"].split("_")
            if k[0]=="L":
                names=["L/"+r["group"],"L/"+r["group"]+"/"+k[1]]
            else:
                names=["W/"+r["group"],"W/"+r["group"]+"/"+k[1],"W/"+r["group"]+"/"+k[0]]
            for name in names:
                groups.setdefault(name,[]).append(r)
    for name in ("original","static","switch","unit"):
        assert len(groups["L/"+name])==64
    assert len(groups["W/recover"])==756 and len(groups["W/maintain"])==4414
    out={k:summarize(v,k.startswith("W")) for k,v in groups.items() if len(v)>=16}
    Path("GENFP_GRU_SWITCH_2026-12-12.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

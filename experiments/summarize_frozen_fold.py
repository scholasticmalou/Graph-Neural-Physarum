"""Paired frozen contrasts, keeping post-hoc TV matching separate from native runs."""
import json
import math
from pathlib import Path
from statistics import fmean,median

import torch
from summarize_genfp_water_d2 import cluster,read,digest


def aggregate(rows,k):
    values=[r[k] for key,r in rows]
    out=dict(n=len(rows))
    for f in ("first","first_new","first_target","ok","new","tight_lost","target"):
        out[f]=sum(v[f] for v in values)
    for f in ("total_tv","net","area","first_depth","first_move","extra"):
        out[f]=fmean(v[f] for v in values)
    out["clean"]=sum(v["ok"] and not v["new"] for v in values)
    return out


def compare(rows,a,b):
    pairs=[(k,r[a],r[b]) for k,r in rows]
    out={f:cluster(pairs,f) for f in ("first","first_new","first_depth","ok","new","area","total_tv")}
    for k in ("first","new","ok"):
        out[k]["a_only"]=sum(l[k] and not r[k] for _,l,r in pairs)
        out[k]["b_only"]=sum(r[k] and not l[k] for _,l,r in pairs)
    return out


def summarize(rows):
    assert len(rows)==len(set((k,r["head"]) for k,r in rows))==80
    result={"native":{},"contrast":{},"matching":{}}
    for k in rows[0][1]:
        if not k.startswith(("plain","fold")):
            continue
        if not k.endswith("_full"):
            v=aggregate(rows,k)
            if k.endswith(("_ray","_upfold")):
                v={a:v[a] for a in ("n","first","first_target","first_new","first_depth","first_move")}
            result["native"][k]=v
    for s in ("0","1"):
        p="plain"+s
        f="fold"+s
        for a,b in ((f,f+"_base"),(f,f+"_noD"),(f+"_base",p),("fold0",p),
                    (p+"_first",p),("fold0",p+"_first")):
            result["contrast"][a+"_minus_"+b]=compare(rows,a,b)
        # A fixed scale is applied at every update. Compare only exact matches.
        paired=[(k,r) for k,r in rows if r["match"][p]["residual"]<=1e-5]
        for k,r in rows:
            assert abs(r[p+"_first"]["first_move"]-r["fold0"]["first_move"])<1e-7
            assert abs(r[p+"_ray"]["first_move"]-r["fold0"]["first_move"])<1e-10
            assert abs(r[p+"_upfold"]["first_move"]-r[p]["first_move"])<1e-7
        for a,b in ((p+"_ray","fold0"),(p+"_upfold",p)):
            result["contrast"][a+"_minus_"+b]={t:cluster([(k,r[a],r[b]) for k,r in rows],t)
                                                for t in ("first","first_new","first_depth")}
        result["matching"][p]=dict(
            n=len(paired),misses=[(k,r["head"],r["match"][p]) for k,r in rows if r["match"][p]["residual"]>1e-5],
            max_error=max(r["match"][p]["residual"] for k,r in paired),
            first_alpha=median(r["match"][p]["first"] for k,r in rows),
            full_alpha=median(r["match"][p]["full"] for k,r in paired),
            reverse_alpha=median(r["match"][p]["reverse"] for k,r in rows),
            first_scaled_total=aggregate(rows,p+"_first"),
            same_tv={a:aggregate(paired,a) for a in (p,p+"_full","fold0")},
            scale_change=compare(paired,p+"_full",p),remaining=compare(paired,"fold0",p+"_full"))
    return result


def archive():
    audit={}
    files=[read(p) for p in sorted(Path("prior/eval").glob("*.json"))]
    for arm in ("plain","market","fold"):
        current={}
        for s in ("0","1"):
            tag=arm+s
            state=torch.load(f"out/{tag}/e12.pt",map_location="cpu",weights_only=True)
            rec={"readout_norm":state["readout.weight"].norm().item()}
            if arm!="plain":
                bias=state["market.head.bias"]
                rec["gain_bias"]=torch.nn.functional.softplus(bias[0]).item()
                rec["interval_bias"]=3*torch.sigmoid(bias[1]).item()
            logs=[]
            tvs=[]
            intervals=[]
            for d in files:
                if d["split"].startswith("fresh"):
                    data=d["result"]["nominal"]
                    tvs.extend(v["total_tv"] for v in data[tag])
                    if d["split"]=="fresh_ood" and d["head"]==1:
                        logs.extend(math.log(a["obj"]/b["obj"]) for a,b in zip(data[tag],data["frozen"+s],strict=True))
                elif d["split"]!="val" and arm=="market":
                    intervals.extend(t["interval"] for v in d["result"]["tight"][tag] for t in v["actions"])
            assert len(tvs)==80 and len(logs)==16
            current[tag]=dict(rec,nominal_tv=fmean(tvs),ood_unequal_pct=100*math.expm1(fmean(logs)),
                              interval=fmean(intervals) if intervals else None)
        current["combined_pct"]=100*(math.sqrt(math.prod(1+v["ood_unequal_pct"]/100 for v in current.values()))-1)
        audit[arm]=current
    return audit


def main():
    data={"tight":[],"wide":[]}
    hashes={}
    for i in range(20):
        path=Path(f"diag/{i}.json")
        d=read(path)
        hashes[path.name]=digest(path)
        for j in range(8):
            row={a:dict(v[j],first_move=v[j]["moves"][0],extra=v[j]["total_tv"]-v[j]["net"])
                 for a,v in d["paths"].items()}
            row.update(head=d["head"],match={k:{t:a[j] for t,a in v.items()} for k,v in d["matches"].items()})
            data[d["mode"]].append((d["split"]+"_"+str(d["j"]+j),row))
    report={k:summarize(v) for k,v in data.items()}
    report.update(archive=archive(),hashes=hashes)
    file=Path("GENFP_FOLD_REPLAY_2026-12-12.json")
    file.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(digest(file))


if __name__=="__main__":
    main()

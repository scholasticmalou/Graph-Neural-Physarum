"""Pair full-budget GenFP outcomes, retaining original topology clusters."""

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from summarize_genfp_water_d2 import measure, metric, cluster

ARMS=("write","keep","reset","unit")


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def paired(rows,field,log=False):
    result={}
    for arm in ARMS[1:]:
        pairs=[(k,r["write"],r[arm]) for k,r in rows]
        result[arm]=cluster(pairs,field,log=log)
        if field=="ok":
            result[arm].update(write_only=sum(x["ok"] and not y["ok"] for _,x,y in pairs),
                               other_only=sum(y["ok"] and not x["ok"] for _,x,y in pairs))
    return result


def collect_water():
    groups=defaultdict(list)
    frozen=read("d2/frozen.json")
    for path in sorted(Path("paths").glob("[24]*.json")):
        block=read(path)
        n,h,i=path.stem.split("_")
        ref=Path("d2/results")/path.name
        assert digest(ref)==block["ref"] and block["key"]==path.stem
        previous=read(ref)["rows"]
        assert len(block["rows"])==2*len(previous)
        for j,r in enumerate(block["rows"]):
            old=previous[j%len(previous)]
            seed=j//len(previous)
            assert (r["seed"],r["pipe"],r["group"])==(seed,old["pipe"],old["group"])
            paths={"write":r["write"],"unit":old["unit"],"keep":old[f"keep{seed}"],"reset":old[f"reset{seed}"]}
            row={a:measure(p,a if a!="write" else "keep",int(h),frozen["tolerance"]) for a,p in paths.items()}
            row["seed"]=seed
            top=n+"_"+i
            for group in ([r["group"],"deficit"] if r["group"]!="maintain" else ["maintain"]):
                for part in ("all",n+"_"+h,"head"+h):
                    groups[group+"/"+part].append((top,row))
    assert len(groups["recover/all"])==756 and len(groups["maintain/all"])==4414
    assert len(groups["unwitnessed/all"])==2
    out={}
    for name,rows in groups.items():
        item={"events":len(rows)//2}
        for arm in ARMS:
            item[arm]=metric([r[arm] for _,r in rows if arm!="unit" or r["seed"]==0])
            if arm!="unit":
                item[arm]["by_seed"]=[metric([r[arm] for _,r in rows if r["seed"]==s]) for s in (0,1)]
        for field in ("ok","first_ok","area","move","diss","final"):
            item[field+"_vs"]=paired(rows,field,log=field=="diss")
        out[name]=item
    return out


def collect_linear():
    groups=defaultdict(list)
    for seed in (0,1):
        src=read(f"paths/L_{seed}.json")
        assert len(src)==64 and len({(r["n"],r["index"],r["direction"],r["model"]) for r in src})==64
        for r in src:
            assert r["seed"]==seed
            row={"seed":seed}
            initial=r["write"]["states"][0]
            for arm in ARMS:
                p=r[arm]
                assert len(p["cost"])==9 and p["evaluations"]<=9 and p["material"]<=.25+1e-12
                np.testing.assert_allclose(p["states"][0],initial,atol=1e-11,rtol=1e-9)
                net=.5*np.abs(np.array(p["states"][-1])-initial).sum()
                row[arm]=dict(ok=True,first=p["cost"][1],auc=sum(p["cost"]),end=p["cost"][-1],
                              move=p["material"],net=net,extra=p["material"]-net,
                              first_move=.5*np.abs(np.array(p["states"][1])-initial).sum())
            groups[f'{r["model"]}/{r["n"]}'].append((r["index"],row))
    out={}
    for key,rows in groups.items():
        assert len(rows)==32
        metrics={field:paired(rows,field,log=True) for field in ("first","auc","end")}
        metrics["by_seed"]=[{k:paired([(i,r) for i,r in rows if r["seed"]==s],k,log=True)
                             for k in ("auc","end")} for s in (0,1)]
        for arm in ARMS:
            metrics[arm]={k:median(r[arm][k] for _,r in rows) for k in ("move","net","extra","first_move")}
        out[key]=metrics
    return out


def trajectory_audit():
    linear=[r for seed in (0,1) for r in read(f"paths/L_{seed}.json") if r["model"]=="switch"]
    result={}
    for n in (20,40):
        group=[r for r in linear if r["n"]==n]
        result[str(n)]={arm:[100*math.expm1(np.mean([math.log(r["write"]["cost"][i]/r[arm]["cost"][i])
                         for r in group])) for i in range(9)] for arm in ("keep","reset")}
    incident=[]
    for path in sorted(Path("paths").glob("[24]*.json")):
        refs=read(Path("d2/results")/path.name)["rows"]
        for i,r in enumerate(read(path)["rows"]):
            if r["group"]=="recover":
                ref=refs[i%len(refs)]
                incident.append({a:(r[a] if a=="write" else ref[a+str(r["seed"])])["path"]
                                 for a in ("keep","write","reset")})
    result["water"]={}
    for t in (1,2,3,5,15):
        states=[{arm:p[min(t,len(p)-1)] for arm,p in r.items()} for r in incident]
        ok=lambda s:s["nom_max_deficit"]<=1e-6
        cell={a:sum(ok(r[a]) for r in states) for a in ("write","keep","reset")}
        for a in ("keep","reset"):
            ratios=[math.log(r["write"]["nom_diss_kw"]/r[a]["nom_diss_kw"]) for r in states
                    if ok(r["write"]) and ok(r[a])]
            cell["diss_vs_"+a]=100*math.expm1(np.mean(ratios))
        result["water"][t]=cell
    return result


def cross_audit():
    all_rows=[r for i in range(12) for r in read(f"cross/{i}.json")]
    out={}
    for name in ("L_20","L_40","water"):
        rows=[r for r in all_rows if (not r["key"].startswith("L_") if name=="water"
                                      else r["key"].startswith(name+"_"))]
        assert len(rows)==(756 if name=="water" else 32)
        mobile=[r for r in rows if r["r_free"] and r["w_free"]]
        cols=("rr","wr","rw","ww")
        common=[r for r in mobile if name!="water" or all(r[a][1]<=1e-6 for a in cols)]
        delta={a:100*math.expm1(np.mean([math.log(r[a][0]/r["rr"][0]) for r in common])) for a in cols}
        out[name]={"n":len(rows),"both_mobile":len(mobile),"common_service":len(common),
                   "t2_pct_vs_rr":delta,"diagonal_ww_vs_rr":delta["ww"],
                   "service":{a:sum(r[a][1]<=1e-6 for r in mobile) for a in cols} if name=="water" else None}
    return out


if __name__=="__main__":
    result={"linear":collect_linear(),"water":collect_water(),"posthoc_t2":cross_audit(),
            "trajectory":trajectory_audit(),
            "inputs":{p.name:digest(p) for p in Path("paths").glob("*.json")}}
    assert len(result["inputs"])==82
    Path("GENFP_GRU_TRANSFER_2026-12-12.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

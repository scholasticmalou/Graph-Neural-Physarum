"""Matched history and exposure contrasts. Resample entire underlying topologies."""
from collections import defaultdict
from pathlib import Path
from statistics import fmean
import json
import math

import numpy as np

from summarize_genfp_water_a2 import comparison
from summarize_genfp_water_d2 import cluster, digest, measure, metric, read


OLD=Path("prior")
EVAL=Path("eval")
ARMS=("static","static_reset","cold_reset","cold","switch_reset","switch")
PAIRS=(("cold_reset","static"),("cold_reset","static_reset"),("switch","cold_reset"),
       ("switch","switch_reset"),("switch_reset","cold_reset"),("cold","cold_reset"),
       ("switch","cold"),("cold_reset","base"),("cold_reset","unit"),("switch","unit"))


def decompose(rows,ref):
    # Exact additive split on one common served set in log space. Report both
    # intervention paths: changing training alone, and changing inference alone.
    by_top=defaultdict(list)
    for key,r in rows:
        by_top[key].append([math.log(r[a]["diss"]) for a in
                            (ref,"cold_reset","switch_reset","cold","switch")])
    counts=np.array([len(g) for g in by_top.values()])
    sums=np.array([np.sum(g,axis=0) for g in by_top.values()])
    idx=np.random.default_rng(191276).integers(0,len(counts),size=(5000,len(counts)))
    means=np.vstack([sums.sum(0)/counts.sum(),sums[idx].sum(1)/counts[idx].sum(1)[:,None]])
    start,cold,reset,adopt,trained=means.T
    data={"total":trained-start,"exposure":cold-start,"history":trained-cold,
          "training_at_reset":reset-cold,"inference_after_training":trained-reset,
          "inference_before_training":adopt-cold,"training_at_keep":trained-adopt}
    out={}
    for name,v in data.items():
        changes=100*np.expm1(v)
        out[name]=dict(pct=float(changes[0]),ci95=np.quantile(changes[1:],[.025,.975]).tolist())
    total=data["total"]
    if np.quantile(total[1:],[.025,.975]).prod()>0 and abs(total[0])>1e-5:
        ratio=np.divide(data["exposure"],total,out=np.full_like(total,np.nan),where=total!=0)
        out["log_exposure_share"]=dict(value=float(ratio[0]),ci95=np.nanquantile(ratio[1:],[.025,.975]).tolist())
    return out


def summary(rows):
    out={a:metric([r[a] for _,r in rows if a!="unit" or r["seed"]==0])
         for a in (*ARMS,"base","unit")}
    out["topologies"]=len(set(k for k,r in rows))
    out["comparisons"]={a+"_vs_"+b:comparison(rows,a,b) for a,b in PAIRS}
    for a,b in (*PAIRS,("static","unit")):
        contrast=out["comparisons"].setdefault(a+"_vs_"+b,{})
        for field in ("first_deficit","probe_delay","area_without_probe_slots"):
            contrast[field]=cluster([(k,r[a],r[b]) for k,r in rows],field)
    served=[(k,r) for k,r in rows if all(r[a]["ok"] for a in (*ARMS,"unit"))]
    out["common"]=len(served)
    if served:
        out["split"]={a:decompose(served,a) for a in ("static","static_reset")}
    return out


def events():
    frozen=read(Path("d2/frozen.json"))
    old_path=OLD/"GENFP_WATER_A2_2026-12-12.json"
    assert digest(old_path)=="cc81989181fd1fc7e5028ae05895c851df55992ca8822fdd884587bcac68c1e7"
    old=read(old_path)
    groups=defaultdict(list)
    weights={}
    hashes={}
    for name in frozen["hashes"]:
        if not name.startswith("events/"):
            continue
        key=Path(name).stem
        n,h,i=key.split("_")
        d2=Path("d2/results")/f"{key}.json"
        original=read(d2)["rows"]
        for seed in (0,1):
            path=EVAL/f"{key}_{seed}.json"
            prev=OLD/path
            assert digest(prev)==old["hashes"][prev.name]
            hashes[path.name]=digest(path)
            new,prior=read(path),read(prev)
            assert new["reference"]==prior["reference"]==digest(d2)
            assert new["key"]==key and new["seed"]==seed
            assert weights.setdefault(seed,new["weights"]["cold"])==new["weights"]["cold"]
            for v,p,d in zip(new["rows"],prior["rows"],original,strict=True):
                assert v["pipe"]==p["pipe"]==d["pipe"] and v["group"]==p["group"]==d["group"]
                row={"seed":seed}
                for a in ("unit","base",*ARMS):
                    mode="reset" if a.endswith("_reset") else "keep"
                    if a=="unit":
                        record,mode=d["unit"],"unit"
                    elif a=="base":
                        record=d[f"keep{seed}"]
                    else:
                        record=(v if a.startswith("cold") else p)[a.split("_")[0]+"_"+mode]
                    x=measure(record,mode,int(h),frozen["tolerance"])
                    assert math.isclose(x["initial"],row.get("unit",x)["initial"],rel_tol=1e-7,abs_tol=1e-7)
                    assert (x["initial"]<=frozen["tolerance"])==(v["group"]=="maintain")
                    row[a]=x
                pair=(n+"_"+i,row)
                groups[v["group"]+"/all"].append(pair)
                if v["group"]!="maintain":
                    groups["deficit/all"].append(pair)
                if v["group"]=="recover":
                    for sub in (n+"_"+h,"head"+h,"seed"+str(seed)):
                        groups["recover/"+sub].append(pair)
    assert len(hashes)==160 and [len(groups[g+"/all"]) for g in ("recover","maintain","deficit")]==[756,4414,758]
    result={k:summary(rows) for k,rows in groups.items() if len(rows)>2}
    for group in ("recover/all","maintain/all","deficit/all"):
        for arm in ("static","switch","base","unit"):
            expected=old["groups"][group][arm]
            assert result[group][arm]=={k:v for k,v in expected.items() if k!="by_seed"}
    return result,weights,hashes


def nominal():
    result={}
    for seed in (0,1):
        path=EVAL/f"nominal{seed}.json"
        old=read(OLD/path)
        for k,cells in read(path).items():
            assert len(cells)==(24 if k.startswith("id") else 16)
            logs=[]
            served=0
            for a,b in zip(cells,old[k]["base"],strict=True):
                assert a["graph"]==b["graph"]
                x,y=a["scores"][-1],b["scores"][-1]
                assert y["nom_max_deficit"]<=1e-4
                if x["nom_max_deficit"]<=1e-4:
                    served+=1
                    logs.append(math.log(x["nom_obj"]/y["nom_obj"]))
            result[f"{k}_{seed}"]=dict(n=len(cells),ok=served,vs_base_pct=100*math.expm1(fmean(logs)) if logs else None)
    assert len(result)==8
    return result


def cities(weights):
    out={}
    for name in ("modena","pescara","hanoi"):
        new=read(EVAL/f"{name}.json")
        orig=read(Path(f"a1/out/{name}.json"))
        records=[r for r in orig["runs"] if r["method"]=="probe"]+new
        assert len(records)==4
        out[name]={}
        for r in records:
            seed=r["seed"]
            if r["method"]=="cold":
                assert r["weights"]==weights[seed]
            path=r["path"]
            assert len(path)==16
            trace=[p["nom_max_deficit"] for p in path]
            out[name][r["method"]+str(seed)]={"trace":trace,"first":r["first_service"],
                  "least":min(trace),"best_t":r["least_deficit"],"final":trace[-1],
                  "diss":path[-1]["nom_diss_kw"],"served":path[-1]["service"]}
    return out


if __name__=="__main__":
    data,weights,hashes=events()
    package=dict(groups=data,weights=weights,hashes=hashes,nominal=nominal(),cities=cities(weights))
    dest=Path("GENFP_WATER_A3_2026-12-12.json")
    dest.write_text(json.dumps(package,indent=2,allow_nan=False)+"\n")
    print(digest(dest))

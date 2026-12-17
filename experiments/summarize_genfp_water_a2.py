"""Matched gate, material and delivery effects from the frozen A2 evaluation."""

from collections import defaultdict
from pathlib import Path
from statistics import fmean
import json
import math

from summarize_genfp_water_d2 import cluster, digest, measure, metric, read


ARMS=("base","static","switch")
METHODS=("stay","unit","base","static","switch","base_reset","static_reset","switch_reset")


def gates(rows,arm):
    out={}
    values=[r["gates"][arm] for _,r in rows]
    for k in ("z","r","carry_logit_rms","write_logit_rms","carry_write_cos","z_low","z_high"):
        out[k]={stage:fmean(v[stage][k] for v in values) for stage in ("intact","shock")}
    out["change"]=cluster([(k,r["gates"][arm]["shock"],r["gates"][arm]["intact"]) for k,r in rows],"z")
    return out


def comparison(rows,a,b):
    pairs=[(k,r[a],r[b]) for k,r in rows]
    out={f:cluster(pairs,f,log=f=="diss") for f in ("first_ok","ok","area","final","diss","move","net")}
    out["only_a"]=sum(x["ok"] and not y["ok"] for _,x,y in pairs)
    out["only_b"]=sum(y["ok"] and not x["ok"] for _,x,y in pairs)
    return out


def summary(rows):
    result={"events":len(rows)//2,"topologies":len({k for k,_ in rows})}
    for method in METHODS:
        result[method]=metric([r[method] for _,r in rows if method not in ("unit","stay") or r["seed"]==0])
        if method not in ("unit","stay"):
            result[method]["by_seed"]=[metric([r[method] for _,r in rows if r["seed"]==s]) for s in (0,1)]
    result["gate"]={a:gates(rows,a) for a in ARMS}
    result["gate_seed"]=[{a:gates([(k,r) for k,r in rows if r["seed"]==s],a) for a in ARMS} for s in (0,1)]
    for a,b in (("switch","unit"),("base","unit"),("static","unit"),("switch","base"),
                ("switch","static"),("switch","switch_reset"),("base","base_reset"),
                ("static","static_reset"),("switch_reset","unit")):
        result[a+"_vs_"+b]=comparison(rows,a,b)
    # Fixed denominator: only trajectories nominally served by every primary candidate.
    both=[(k,r) for k,r in rows if all(r[a]["ok"] for a in (*ARMS,"unit"))]
    result["all_served_pairs"]=len(both)
    if both:
        result["all_served_diss_vs_unit"]={a:cluster([(k,r[a],r["unit"]) for k,r in both],
                                                     "diss",log=True) for a in ARMS}
    return result


def nominal():
    rows={}
    for seed in (0,1):
        d=read(Path(f"eval/nominal{seed}.json"))
        assert set(d)=={"id_0","id_1","ood_0","ood_1"}
        for key,cells in d.items():
            size=24 if key.startswith("id") else 16
            assert all(len(cells[a])==size for a in ARMS)
            assert all([r["graph"] for r in v]==[r["graph"] for r in cells["base"]] for v in cells.values())
            row={}
            for arm in ARMS:
                pairs=[(x["scores"][-1],y["scores"][-1]) for x,y in zip(cells[arm],cells["base"],strict=True)]
                ok=lambda x:x["nom_max_deficit"]<=1e-4
                logs=[math.log(x["nom_obj"]/y["nom_obj"]) for x,y in pairs if ok(x) and ok(y)]
                delta=100*math.expm1(fmean(logs)) if logs else None
                row[arm]={"n":size,"ok":sum(ok(x) for x,y in pairs),"common":len(logs),
                          "vs_base_pct":delta,"mean_cost_served":fmean(x["nom_obj"] for x,y in pairs if ok(x))
                          if any(ok(x) for x,y in pairs) else None,
                          "passes":sum(ok(x)-ok(y) for x,y in pairs)>=0 and delta is not None and delta<=2.}
            rows[f"{key}_{seed}"]=row
    return rows


def collect():
    frozen=read(Path("d2/frozen.json"))
    groups=defaultdict(list)
    shas={}
    model_hashes={}
    for name in frozen["hashes"]:
        if not name.startswith("events/"):
            continue
        key=Path(name).stem
        n,h,i=key.split("_")
        original=Path(f"d2/results/{key}.json")
        ref=read(original)["rows"]
        for seed in (0,1):
            path=Path(f"eval/{key}_{seed}.json")
            doc=read(path)
            assert doc["seed"]==seed and doc["key"]==key and doc["reference"]==digest(original)
            assert model_hashes.setdefault(seed,doc["weights"])==doc["weights"]
            shas[path.name]=digest(path)
            for v,old in zip(doc["rows"],ref,strict=True):
                assert (v["group"],v["pipe"])==(old["group"],old["pipe"])
                row={"seed":seed,"gates":v["gates"]}
                for a in ("stay","unit"):
                    row[a]=measure(old[a],a,int(h),frozen["tolerance"])
                for arm in ARMS:
                    for mode in ("keep","reset"):
                        p=old[mode+str(seed)] if arm=="base" else v[arm+"_"+mode]
                        m=measure(p,mode,int(h),frozen["tolerance"])
                        assert math.isclose(m["initial"],row["stay"]["initial"],rel_tol=1e-7,abs_tol=1e-7)
                        row[arm if mode=="keep" else arm+"_reset"]=m
                assert all((row[a]["initial"]<=frozen["tolerance"])==(v["group"]=="maintain") for a in METHODS)
                for arm in ARMS:
                    item=row["gates"][arm]
                    item["dz"]=item["shock"]["z"]-item["intact"]["z"]
                for group in ([v["group"],"deficit"] if v["group"]!="maintain" else [v["group"]]):
                    for part in ("all",n+"_"+h,"head"+h):
                        groups[group+"/"+part].append((n+"_"+i,row))
    assert len(shas)==160 and len(groups["recover/all"])==756 and len(groups["deficit/all"])==758
    assert len(groups["maintain/all"])==4414
    results={}
    for k,rows in groups.items():
        if len(rows)<4 and not k.endswith("/all"):
            continue
        results[k]=summary(rows)
        pairs=[(key,r["gates"]["switch"],r["gates"]["static"]) for key,r in rows]
        results[k]["shock_change_switch_minus_static"]=cluster(pairs,"dz")
    return results,shas,model_hashes


if __name__=="__main__":
    data,sha,models=collect()
    summary_file=Path("GENFP_WATER_A2_2026-12-12.json")
    package={"groups":data,"nominal":nominal(),"hashes":sha,"model_hashes":models}
    summary_file.write_text(json.dumps(package,indent=2,allow_nan=False)+"\n")
    for group in ("recover/all","maintain/all","deficit/all"):
        q=data[group]
        print(group,[(a,q[a]["ok"],q[a]["n"],q[a]["area"]) for a in METHODS])
    print(digest(summary_file))

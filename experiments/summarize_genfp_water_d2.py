"""D2 paired recovery and maintenance by incident, with topology-clustered intervals."""

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median

import numpy as np


ROOT = Path("d2")
ARMS = ("stay","keep","reset","frozen","unit")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(record, mode, head, tol):
    p = record["path"]
    assert 1 <= len(p) <= 16 and p[0]["cost"] == 1
    assert p[-1]["cost"] <= record["used"] <= 31
    assert all(s["cost"] < t["cost"] for s,t in zip(p,p[1:]))
    if mode in ("keep","reset","frozen"):
        for i,s in enumerate(p):
            assert s["cost"] == 1+i+head*(min(i,1) if mode=="frozen" else i)
    move = sum(s["move"] for s in p)
    assert 0 <= record["net"] <= move+1e-11 and move<=.25+1e-11
    delivered = [p[0]]*31
    for s in p:
        delivered[s["cost"]-1:] = [s]*(32-s["cost"])
    deficit = [s["nom_max_deficit"] for s in delivered]
    good = [d<=tol for d in deficit]
    # Remove only the clock slots spent on empty-load probes, keeping every
    # delivered state and padding the shortened trajectory with the terminal.
    delay = 0.
    if head and mode in ("keep","reset","frozen"):
        prior=p[:-1] if mode!="frozen" else p[:1]
        delay=sum(t["nom_max_deficit"]-deficit[-1] for t in prior)
    start = next((i+1 for i in range(31) if all(good[i:])),None)
    ok_diss = [s["nom_diss_kw"] for s in p if s["nom_max_deficit"]<=tol]
    return dict(ok=good[-1],always=all(good),ever=any(good),sustained=start,
                relost=any(l and not r for l,r in zip(good,good[1:])),
                initial=deficit[0],final=deficit[-1],area=sum(deficit),
                diss=p[-1]["nom_diss_kw"],obj=p[-1]["nom_obj"],
                rebound=p[-1]["nom_diss_kw"]/min(ok_diss)-1 if good[-1] else None,
                first_ok=p[min(1,len(p)-1)]["nom_max_deficit"]<=tol,
                first_deficit=p[min(1,len(p)-1)]["nom_max_deficit"],
                first_tv=p[min(1,len(p)-1)]["move"],probe_delay=delay,area_without_probe_slots=sum(deficit)-delay,
                exhausted=move>=.25-1e-9,move=move,net=record["net"],used=record["used"],steps=len(p)-1)


def metric(data):
    if not data:
        return None
    m = {k: fmean(d[k] for d in data) for k in ("initial","final","area","move","net","used","steps")}
    m.update({k:sum(d[k] for d in data) for k in ("ok","always","ever","relost","first_ok","exhausted")})
    m.update({k:fmean(d[k] for d in data) for k in ("first_deficit","probe_delay","area_without_probe_slots")})
    m["median_first_tv"]=median(d["first_tv"] for d in data)
    m["exhausted_failed"]=sum(d["exhausted"] and not d["ok"] for d in data)
    success = [d for d in data if d["ok"]]
    m.update(n=len(data),max_final=max(d["final"] for d in data),
             sustained_median=median(d["sustained"] for d in success) if success else None,
             median_rebound_pct=median(d["rebound"] for d in success)*100 if success else None,
             rebound_over_2=sum(d["rebound"]>.02 for d in success))
    return m


def cluster(pairs, field, *, log=False):
    by_top = defaultdict(list)
    for key,a,b in pairs:
        if log and not (a["ok"] and b["ok"]):
            continue
        by_top[key].append(math.log(a[field]/b[field]) if log else float(a[field])-float(b[field]))
    if not by_top:
        return None
    count=np.array([len(z) for z in by_top.values()])
    sums=np.array([sum(z) for z in by_top.values()])
    idx=np.random.default_rng(191276).integers(0,len(count),size=(5000,len(count)))
    boot=sums[idx].sum(1)/count[idx].sum(1)
    avg=sums.sum()/count.sum()
    if log:
        avg,boot=100*np.expm1(avg),100*np.expm1(boot)
    return dict(n=int(count.sum()),topologies=len(count),estimate=float(avg),
                ci95=np.quantile(boot,[.025,.975]).tolist() if len(count)>1 else None)


def summarize(rows):
    result={"events":len(rows),"topologies":len(set(key for key,_ in rows))}
    for arm in ARMS:
        result[arm]=metric([v for _,r in rows for v in r[arm]])
        if arm not in ("stay","unit"):
            result[arm]["per_seed"]=[metric([r[arm][s] for _,r in rows]) for s in (0,1)]
        if arm!="keep":
            pairs=[(key,a,r[arm][i%len(r[arm])]) for key,r in rows for i,a in enumerate(r["keep"])]
            result["keep_vs_"+arm]={"recovery_diff":cluster(pairs,"ok"),"area_diff":cluster(pairs,"area"),
                "first_update_diff":cluster(pairs,"first_ok"),
                "common_diss_pct":cluster(pairs,"diss",log=True),
                "only_keep":sum(a["ok"] and not b["ok"] for _,a,b in pairs),
                "only_other":sum(b["ok"] and not a["ok"] for _,a,b in pairs)}
    c=[v for _,r in rows for v in r["contrast"]]
    result["contrast"]={"n":len(c),"lower_total":sum(v["live"]["nom_obj"]<v["intact"]["nom_obj"] for v in c),
        "lower_deficit":sum(v["live"]["nom_max_deficit"]<v["intact"]["nom_max_deficit"] for v in c),
        "higher_deficit":sum(v["live"]["nom_max_deficit"]>v["intact"]["nom_max_deficit"] for v in c),
        "median_tv":median(v["amount"] for v in c)}
    return result


def main():
    frozen=read(ROOT/"frozen.json")
    stamp=digest(ROOT/"frozen.json")
    assert digest(ROOT/"graphs.pt")==frozen["hashes"]["graphs.pt"]
    groups=defaultdict(list)
    hashes={}
    weights=None
    for name,sha in frozen["hashes"].items():
        if not name.startswith("events/"):
            continue
        assert digest(ROOT/name)==sha
        f=read(ROOT/name)
        key=f["key"]
        n,h,i=key.split("_")
        output=ROOT/"results"/f"{key}.json"
        v=read(output)
        hashes[key]=digest(output)
        assert v["events"]==stamp and v["key"]==key and weights in (None,v["weights"])
        weights=v["weights"]
        for entry,row in zip(f["events"],v["rows"],strict=True):
            assert (entry["pipe"],entry["group"])==(row["pipe"],row["group"])
            grp=entry["group"]
            witness=entry["witness"]
            if grp=="recover":
                assert witness["tv"]<=.25+1e-12 and witness["nom_max_deficit"]<=frozen["tolerance"]
            assert (grp=="maintain")== (entry["shock"]["nom_max_deficit"]<=frozen["tolerance"])
            rec={"contrast":[row[f"contrast{s}"] for s in (0,1)]}
            for arm in ARMS:
                tags=[arm] if arm in ("unit","stay") else [arm+"0",arm+"1"]
                rec[arm]=[measure(row[tag],arm,int(h),frozen["tolerance"]) for tag in tags]
                assert all((a["initial"]<=frozen["tolerance"])==(grp=="maintain") for a in rec[arm])
            for seed in (0,1):
                for k,value in row[f"keep{seed}"]["path"][1].items():
                    assert math.isclose(value,row[f"frozen{seed}"]["path"][1][k],rel_tol=1e-8,abs_tol=1e-7)
            for label in (grp,"all_deficit") if grp!="maintain" else (grp,):
                for sub in (f"{n}_{h}",f"head{h}", "all"):
                    groups[label+"/"+sub].append((n+"_"+i,rec))
    assert len(hashes)==80
    output={"manifest":stamp,"weights":weights,"result_sha256":hashes,
            "groups":{k:summarize(rows) for k,rows in groups.items()}}
    path=ROOT/"GENFP_WATER_D2_2026-12-12.json"
    path.write_text(json.dumps(output,allow_nan=False,indent=2)+"\n")
    for k,g in output["groups"].items():
        print(k,g["events"],*(f"{a} {g[a]['ok']}/{g[a]['n']}" for a in ARMS))
    print(digest(path))


if __name__=="__main__":
    main()

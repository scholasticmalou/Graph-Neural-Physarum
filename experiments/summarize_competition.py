"""Report event-level delivery, strength interventions and nominal safeguards."""
from collections import defaultdict
from pathlib import Path
from statistics import fmean,median,pstdev
import json
import math

from summarize_genfp_water_d2 import cluster,digest,read


BASE=("w1","plain","replay","path","gain")
ARMS=BASE+("avg","unit_gain")
PAIRS=(("replay","plain"),("path","replay"),("gain","path"),("gain","avg"),("gain","unit_gain"),
       ("gain","plain"),("path","plain"),("plain","w1"),("replay","w1"),("path","w1"),("gain","w1"))
FLAGS=("first","ok","relost","new","clean","target","tight_lost","final_new")
FIELDS=("first","ok","new","clean","area","diss","obj","total_tv")


def metric(values):
    result=dict(n=len(values))
    result.update({k:sum(r[k] for r in values) for k in FLAGS})
    result.update({k:fmean(r[k] for r in values) for k in
                   ("area","final_gap","best","first_tv","total_tv","net","first_alpha")})
    result["alpha_sd"]=pstdev(r["first_alpha"] for r in values)
    result["alpha_steps"]=[fmean(r["alpha"][i] for r in values) for i in range(15)]
    result["move_steps"]=[fmean(r["moves"][i] for r in values) for i in range(15)]
    first=[r["first_service"] for r in values if r["first_service"] is not None]
    result["ever"]=len(first)
    result["first_service_median"]=median(first) if first else None
    return result


def contrasts(rows,arms,full):
    result={k:metric([r[k] for key,r in rows]) for k in arms}
    result.update(graphs=len({key for key,r in rows}))
    for a,b in PAIRS:
        if b not in arms:
            continue
        pairs=[(key,r[a],r[b]) for key,r in rows]
        comparison=dict(only_a=sum(x["ok"] and not y["ok"] for _,x,y in pairs),
                        only_b=sum(y["ok"] and not x["ok"] for _,x,y in pairs))
        for field in FIELDS if full else ("obj",):
            comparison[field]=cluster(pairs,field,log=field in ("obj","diss"))
        result[a+"_vs_"+b]=comparison
    return result


def verify_row(r):
    assert len(r["path"])==16 and len(r["moves"])==len(r["alpha"])==15
    assert (r["path"][-1]<=1e-4)==r["ok"] and (r["path"][1]<=1e-4)==r["first"]
    assert r["clean"]==(not r["new"] and r["ok"])
    assert math.isclose(sum(r["moves"]),r["total_tv"]) and math.isclose(sum(r["path"][1:]),r["area"])
    assert 0<=r["net"]<=r["total_tv"]+1e-10
    assert abs(sum(r["final"])-1)<1e-10
    assert r["diss"]>0 and r["obj"]>0 and all(0<a<2 for a in r["alpha"])


def collect():
    groups=defaultdict(list)
    stamps={}
    schedules=[read(Path(f"eval/schedule{s}.json")) for s in (0,1)]
    seen=set()
    for shard in range(40):
        path=Path(f"eval/{shard}.json")
        d=read(path)
        stamps[path.name]=digest(path)
        if shard==0:
            weights=d["weights"]
        assert weights==d["weights"] and d["shard"]==shard and d["independent"]==(shard<20)
        independent=d["independent"]
        prefix="new" if independent else "old"
        arms=ARMS if independent else BASE
        head=d["head"]
        size=d["split"].split("_")[-1]
        for task,output in d["outputs"].items():
            for seed in (0,1):
                for ix in range(8):
                    row={arm:output[arm+str(seed)][ix] for arm in arms}
                    graph=f"{size}_{d['j']+ix}"
                    index=(prefix,task,graph,seed,head)
                    assert index not in seen
                    seen.add(index)
                    assert len({v["start"] for v in row.values()})==1
                    for v in row.values():
                        verify_row(v)
                    if independent:
                        assert row["avg"]["alpha"]==schedules[seed]["profile"]
                        assert row["unit_gain"]["alpha"]==[1.]*15
                    for group in ("all",size,f"head{head}",f"seed{seed}",f"{size}_{head}",f"{size}_{head}_{seed}"):
                        groups["/".join([prefix,task,group])].append((graph,row))
    assert len(seen)==960
    result={}
    for k,rows in groups.items():
        prefix,task,group=k.split("/")
        if group=="all":
            assert len(rows)==160
        result[k]=contrasts(rows,ARMS if prefix=="new" else BASE,group=="all")
    return dict(groups=result,weights=weights,hashes=stamps,schedules=schedules)


def decision(data):
    groups=data["groups"]
    checks={}
    for arm,ref in (("replay","plain"),("path","replay"),("gain","path")):
        protection={}
        for split in ("id","ood"):
            for h in (0,1):
                d=groups[f"new/nominal/{split}_{h}"]
                cost=d[arm+"_vs_w1"]["obj"]
                protection[f"{split}_{h}"]=d[arm]["ok"]>=d["w1"]["ok"] and cost is not None and cost["estimate"]<=2
        indicators={}
        for scope in (["avg",ref] if arm=="gain" else [ref]):
            for task in ("tight","wide"):
                d=groups[f"new/{task}/all"][arm+"_vs_"+scope]
                indicators[f"{task}_vs_{scope}"]=dict(coverage=d["ok"]["estimate"]>=-.02,
                    positive=[k for k in ("new","area") if d[k]["ci95"][1]<0],
                    negative=[k for k in ("new","area") if d[k]["ci95"][0]>0])
        checks[arm]=dict(protection=protection,service=indicators)
    return checks


if __name__=="__main__":
    data=collect()
    data["checks"]=decision(data)
    target=Path("GENFP_COMPETITION_SCALE_2026-12-12.json")
    target.write_text(json.dumps(data,allow_nan=False,indent=2))
    print(digest(target),data["checks"])

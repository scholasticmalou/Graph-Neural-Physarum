"""Final delivery, observed vs hidden service change and continued efficiency."""
from collections import defaultdict
from pathlib import Path
import json
import math
from statistics import fmean, median
import summarize_closedloop as base

ARMS = ("mix","pair","cross")
ALL = ("w1","replay","path","margin",*ARMS)
TAGS = ("independent","confirm","final","next")
PAIRS = (("mix","margin"),("pair","mix"),("cross","pair"),("cross","margin"))


def post(row):
    first = row["first_service"]
    available = first is not None and first<15
    stable = available and max(row["path"][first:])<=1e-4
    saving = (1-row["diss"]/row["diss_t"][first])*100 if stable else None
    blind = row["blind_path"][-1]<=1e-4
    row.update(available=available,stable=stable,reopened=available and not stable,
               continued=stable and saving>0, saving=saving,
               blind=blind,
               blind_area=sum(row["blind_path"][1:]),
               restored_by_signal=int(row["ok"])-int(blind))


def response(rows,policies,pairs=PAIRS):
    metrics = {}
    for arm in policies:
        values = [r[arm] for _,r in rows]
        stable = [v for v in values if v["stable"]]
        counts = {k:sum(r[k] for r in values) for k in
                  ("available","stable","reopened","continued","blind","blind_clean","restored_by_signal")}
        counts["rescued"] = sum(r["ok"] and not r["blind"] for r in values)
        counts["lost"] = sum(not r["ok"] and r["blind"] for r in values)
        counts["median_saved_pct"] = median(x["saving"] for x in stable) if stable else None
        counts["blind_area"] = fmean(x["blind_area"] for x in values)
        counts["response"] = base.cluster([(key,r[arm],dict(ok=r[arm]["blind"])) for key,r in rows],"ok")
        metrics[arm] = counts
    for arm,ref in pairs:
        if arm not in policies:
            continue
        matched = []
        for key,r in rows:
            a,b = r[arm],r[ref]
            if a["stable"] and b["stable"]:
                start = max(a["first_service"],b["first_service"])
                matched.append((key,*(dict(ok=True,diss=x["diss"],ratio=x["diss"]/x["diss_t"][start]) for x in (a,b))))
        metrics[arm+"_vs_"+ref] = {k:base.cluster(matched,k,log=True) for k in ("diss","ratio")}
    return metrics


def summarize(reference=False,*,arms=ARMS,comparisons=PAIRS,filename="GENFP_CONDITION_2026-12-12.json"):
    policies = ALL[:4] if reference else (*ALL[:4],*arms)
    stamps = None if reference else base.read(Path("locked.json"))["weights"]
    groups,files,seen = defaultdict(list),{},set()
    for i in range(60 if reference else 0,80):
        file = Path(f"eval/{'ref' if reference else ''}{i}.json")
        data = base.read(file)
        files[i] = base.digest(file)
        tag = TAGS[i//20]
        folder = Path(tag)
        assert data["shard"]==i and base.digest(folder/"seal.json")==data["seal"]
        if stamps is None:
            stamps=data["hashes"]
        assert stamps==data["hashes"]
        head = data["head"]
        size = data["split"].split("_")[-1]
        keys = base.read(folder/"seal.json")[data["split"]]["keys"]
        for task,out in data["outputs"].items():
            for s in (0,1):
                for j in range(8):
                    key = keys[data["j"]+j]
                    token = tag,task,key,head,s
                    assert token not in seen
                    seen.add(token)
                    vals = {p:out[p+str(s)][j] for p in policies}
                    assert len({r["start"] for r in vals.values()})==1
                    for r in vals.values():
                        base.verify_row(r)
                        first = next((k for k in range(1,16) if r["path"][k]<=1e-4),None)
                        assert r["first_service"]==first and r["relost"]==(first is not None and not r["ok"])
                        if tag=="next" and task in ("tight","wide"):
                            post(r)
                    for part in ("all",f"seed{s}",f"{size}_{head}",f"{size}_{head}_{s}"):
                        groups[f"{tag}/{task}/{part}"].append((key,vals))
    assert len(seen)==(640 if reference else 2080)
    metrics,diagnostics,effects = {},{},{}
    for k,rows in groups.items():
        tag,task,part = k.split("/")
        detail = part=="all"
        normal = task in ("nominal","loose")
        stats = base.summarize(rows,"nominal" if normal else task,detail,policies=policies)
        metrics[k]=stats
        if tag=="next" and not normal and (detail or part.startswith("seed")):
            diagnostics[k]=response(rows,policies,comparisons)
        if not reference and (detail or part in base.CELLS):
            effects[k]={}
            for arm,ref in comparisons:
                pairs = [(key,r[arm],r[ref]) for key,r in rows]
                fields = ["obj","diss"] if normal else ["ok","clean","area","relost","diss"]
                if tag=="next" and not normal:
                    fields += ["continued","restored_by_signal"]
                effects[k][arm+"_vs_"+ref] = {x:base.cluster(pairs,x,log=x in ("obj","diss")) for x in fields}
    if reference:
        for task in ("tight","wide"):
            for arm in policies:
                print(task,arm,diagnostics[f"next/{task}/all"][arm])
        return
    assert metrics["independent/wide/all"]["path"]["relost"]==46
    checks = base.decide(metrics,panels=TAGS,arms=arms,policies=policies)
    output = Path(filename)
    output.write_text(json.dumps(dict(groups=metrics,files=files,weights=stamps,effects=effects,
                                     diagnostics=diagnostics,checks=checks),allow_nan=False))
    print(base.digest(output), checks)


if __name__=="__main__":
    import sys
    summarize("ref" in sys.argv)

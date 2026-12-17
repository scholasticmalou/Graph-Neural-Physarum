"""A2 post-hoc accounting: when did the paired log dissipation difference arise?"""

from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import fmean

from summarize_genfp_water_d2 import read, digest


def split(rows):
    logs=[]
    for a,b in rows:
        # At the reference's final forward slot, A2 has made at most the same
        # number of updates. The arms use the same probes on this head condition.
        mid=a[min(len(a),len(b))-1]
        if max(s["nom_max_deficit"] for s in (mid,a[-1],b[-1]))>1e-6:
            continue
        before=math.log(mid["nom_diss_kw"]/b[-1]["nom_diss_kw"])
        after=math.log(a[-1]["nom_diss_kw"]/mid["nom_diss_kw"])
        logs.append((before,after))
    early=fmean(x for x,y in logs)
    late=fmean(y for x,y in logs)
    return {"n":len(rows),"common":len(logs),"longer":sum(len(a)>len(b) for a,b in rows),
            "early_pct":100*math.expm1(early),"late_pct":100*math.expm1(late),
            "full_pct":100*math.expm1(early+late)}


def audit():
    groups=defaultdict(list)
    stats=read(Path("GENFP_WATER_A2_2026-12-12.json"))
    for name,sha in stats["hashes"].items():
        path=Path("eval")/name
        assert digest(path)==sha
        doc=read(path)
        ref=read(Path("d2/results")/(doc["key"]+".json"))["rows"]
        seed=doc["seed"]
        for r,b in zip(doc["rows"],ref,strict=True):
            if r["group"]!="recover":
                continue
            pair=r["switch_keep"]["path"]
            for label,baseline in (("base",b["keep"+str(seed)]),("static",r["static_keep"])):
                for suffix in ("all","seed"+str(seed),"head"+doc["key"].split("_")[1]):
                    groups[label+"/"+suffix].append((pair,baseline["path"]))
    results={name:split(rows) for name,rows in groups.items()}
    assert results["base/all"]["n"]==756
    Path("A2_path_audit.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    print(results)


if __name__=="__main__":
    audit()

"""Frozen paired scores. Bootstrap the underlying topology, not steps or edges."""
from collections import defaultdict
from pathlib import Path
from statistics import fmean
import json
import math

from summarize_genfp_water_d2 import cluster,digest,read


ARMS=("frozen","plain","fold","market")
FIELDS=("first","ok","any_ok","target","new","final_new","tight_lost","area","max_final","total_tv","net")


def metrics(rows):
    n=len(rows)
    result=dict(n=n)
    for field in FIELDS:
        values=[r[field] for r in rows]
        result[field]=sum(values) if isinstance(values[0],bool) else fmean(values)
    for field in ("stall","unserved_stall","unmet_steps"):
        result[field]=sum(r[field] for r in rows)
    result["bad_stall_cases"]=sum(r["unserved_stall"]>0 for r in rows)
    result["stalled_at_end"]=sum(not r["ok"] and r["actions"][-1]["move"]<=1e-10 for r in rows)
    result["stayed_stopped"]=sum(any(r["path"][j]>1e-4 and all(t["move"]<=1e-10 for t in r["actions"][j:])
                                      for j in range(14)) for r in rows)
    result["served_diss"]=fmean(r["diss"] for r in rows if r["ok"]) if result["ok"] else None
    result["new_without_target_recovery"]=sum(r["new"] and not r["target"] for r in rows)
    for field in ("eligible","safe","testable","false_protection","unused","nonseller"):
        if field in rows[0]["actions"][0]:
            result[field]=sum(r["actions"][0][field] for r in rows)
    if "interval" in rows[0]["actions"][0]:
        for j in (0,5,14):
            actions=[r["actions"][j] for r in rows]
            result[f"step{j+1}"]=dict(interval=fmean(t["interval"] for t in actions),
                lift=fmean(t["lift"] for t in actions),protected=sum(t["protected"] for t in actions),
                late_test=sum(t.get("late_test",0) for t in actions),
                late_false=sum(t.get("late_false",0) for t in actions))
    return result


def summarize(rows):
    result={arm:metrics([r[arm] for k,r in rows]) for arm in ARMS}
    for a,b in (("plain","frozen"),("market","plain"),("market","fold"),("fold","plain"),("market","frozen")):
        pairs=[(k,r[a],r[b]) for k,r in rows]
        fields=("ok","first","new","tight_lost","area","target","total_tv","diss","obj")
        diff={f:cluster(pairs,f,log=f in ("diss","obj")) for f in fields}
        diff["only_a"]=sum(x["ok"] and not y["ok"] for k,x,y in pairs)
        diff["only_b"]=sum(y["ok"] and not x["ok"] for k,x,y in pairs)
        result[a+"_vs_"+b]=diff
    return result


def main():
    cells=defaultdict(list)
    hashes={}
    seen=set()
    for shard in range(24):
        path=Path(f"eval/{shard}.json")
        d=read(path)
        hashes[path.name]=digest(path)
        if not shard:
            weights=d["weights"]
        assert weights==d["weights"]
        split,head=d["split"],d["head"]
        for task,outputs in d["result"].items():
            assert all(len(v)==8 for v in outputs.values())
            for i in range(8):
                key=split+"_"+str(i+d["j"])
                for seed in (0,1):
                    index=(key,head,task,seed)
                    assert index not in seen
                    seen.add(index)
                    r={arm:outputs[arm+str(seed)][i] for arm in ARMS}
                    assert len({v["start"] for v in r.values()})==1
                    for arm,v in r.items():
                        assert len(v["actions"])==15 and len(v["path"])==16
                        assert math.isclose(sum(v["path"][1:]),v["area"],rel_tol=1e-8)
                        assert v["ok"]==(v["path"][-1]<=1e-4)
                        if task=="tight":
                            assert v["original"]==1
                    if split=="val":
                        cells["val/"+task].append((key,r))
                    else:
                        for sub in ("all",split,split+"_"+str(head),"seed"+str(seed),"head"+str(head)):
                            cells[task+"/"+sub].append((key,r))
    for name in ("tight","wide","nominal"):
        assert len(cells[name+"/all"])==160
    summary={k:summarize(v) for k,v in cells.items()}
    path=Path("GENFP_DEMAND_RELEASE_2026-12-12.json")
    path.write_text(json.dumps(dict(groups=summary,weights=weights,hashes=hashes),indent=2,allow_nan=False))
    print(digest(path))


if __name__=="__main__":
    main()

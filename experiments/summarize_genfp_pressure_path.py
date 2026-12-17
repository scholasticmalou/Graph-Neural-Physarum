"""Summarize pressure signals, head recovery and material steering separately."""
from pathlib import Path
from statistics import median
import json

from summarize_genfp_water_d2 import cluster, read


def inspect(rows):
    def dist(items):
        if not items:
            return None
        return dict(n=len(items),up=sum(r["top_up"] for r in items),
                    added=sum(r["top_added"]>1e-10 for r in items),
                    removed=sum(r["top_added"]<-1e-10 for r in items),
                    gain=sum(r["path"]["raw"]["gain"]>0 for r in items),
                    top_signal=median(r["edges"][next(i for i,e in enumerate(r["edges"]) if e["e"]==r["top"])]["signal"] for r in items))
    count=lambda f:sum(int(f(r)) for r in rows)
    path=lambda r,k:r["path"][k]
    gain=lambda r,k:path(r,k)["gain"]
    ok=lambda r,k:path(r,k)["maximum"]<=1e-4
    full=[r for r in rows if "full_rank" in r["path"]]
    assert all((r["first_order"]>0)==(gain(r,"0.0001")>0) for r in rows)
    assert all(r["far"]["max_signal"]==0 for r in rows)
    assert all(r["upper_room"][r["top"]]>1e-10 for r in rows)
    assert all(abs(path(r,"small_rank")["move"]-path(r,"small_model")["move"])<1e-9 for r in rows)
    def larger(r):
        return [k for k in ("1.5","2.0") if k in r["path"]]
    return dict(n=len(rows),near=dist([r for r in rows if r["hop"]<=2]),
                far=dist([r for r in rows if r["hop"]>=3]),
                far_signals=count(lambda r:r["far"]["max_signal"]>0),
                near_signals=count(lambda r:r["near"]["max_signal"]>0),
                induced_far=count(lambda r:abs(r["far"]["induced"])>1e-12),
                signal_help=count(lambda r:gain(r,"raw")>gain(r,"muted")+1e-7),
                signal_hurt=count(lambda r:gain(r,"raw")<gain(r,"muted")-1e-7),
                median_effect=median(gain(r,"raw")-gain(r,"muted") for r in rows),
                wrong=count(lambda r:r["first_order"]<=0),
                over=count(lambda r:r["first_order"]>0 and gain(r,"raw")<=0),
                positive=count(lambda r:r["first_order"]>0 and gain(r,"raw")>0),
                turned_positive=count(lambda r:r["first_order"]<=0 and gain(r,"raw")>0),
                over_shrink_help=count(lambda r:r["first_order"]>0 and gain(r,"raw")<=0 and
                                         any(gain(r,k)>0 for k in ("0.125","0.25","0.5"))),
                raw_ok=count(lambda r:ok(r,"raw")),larger_feasible=count(lambda r:bool(larger(r))),
                larger_help=count(lambda r:any(gain(r,k)>gain(r,"raw") for k in larger(r))),
                larger_rescue=count(lambda r:not ok(r,"raw") and any(ok(r,k) for k in larger(r))),
                full_n=len(full),rank_served=sum(ok(r,"full_rank") for r in full),
                rank_rescue=sum(ok(r,"full_rank") and not ok(r,"raw") for r in full),
                rank_higher=sum(gain(r,"full_rank")>gain(r,"raw") for r in full),
                median_move=median(path(r,"small_model")["move"] for r in rows),
                medians={k:median(gain(r,k) for r in rows) for k in ("small_rank","small_model","raw")},
                rank_better=count(lambda r:gain(r,"small_rank")>gain(r,"small_model")),
                small_improved={k:count(lambda r:gain(r,k)>0) for k in ("small_model","small_rank")})


def summarize():
    data=[]
    for i in range(20):
        rows=read(Path(f"diag/paired{i}.json"))
        original=Path(f"diag/path{i}.json")
        if original.exists():
            for r,old in zip(rows,read(original),strict=True):
                for t in ("early","late"):
                    assert r[t]["path"]==old[t]["path"]
        data.extend(rows)
    assert len(data)==len({(r["key"],r["seed"]) for r in data})==160
    main=[r for r in data if r["coverage"]>=.8]
    base=lambda r:r["key"].split("_")[0]+"_"+r["key"].split("_")[2]
    paired={}
    for group,records in (("broad",main),("all",data)):
        result=dict(n=len(records),coverage=median(r["coverage"] for r in records))
        for step in (1,5,15):
            cells=[(base(r),{"ok":r["local"][step]<=1e-4},{"ok":r["wide"][step]<=1e-4}) for r in records]
            result[step]=dict(local=sum(l["ok"] for _,l,w in cells),wide=sum(w["ok"] for _,l,w in cells),
                              diff=cluster(cells,"ok"))
        paired[group]=result
    out={"pairs":paired,"hanoi":read(Path("diag/paired-1.json"))}
    for tag in ("early","late","matched"):
        out[tag]=inspect([r[tag] for r in data])
        out[tag]["seeds"]=[inspect([r[tag] for r in data if r["seed"]==s]) for s in (0,1)]
    return out


if __name__=="__main__":
    output=Path("GENFP_PRESSURE_PATH_2026-12-12.json")
    output.write_text(json.dumps(summarize(),allow_nan=False,indent=2))

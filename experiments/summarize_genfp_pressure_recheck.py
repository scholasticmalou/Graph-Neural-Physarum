"""A paired check of deficit-specific response, including the original 1e-7 m cutoff."""
import json
from pathlib import Path
from statistics import fmean, median

from summarize_genfp_water_d2 import cluster, digest, read


def values(a):
    raw=a["steps"]["raw"]
    return dict(hurt=a["effect"] < -1e-7,helped=a["effect"]>1e-7,
                equal_hurt=a["equal_effect"] < -1e-7,
                tenth_mm_hurt=a["effect"]<-.0001,mm_hurt=a["effect"]<-.001,cm_hurt=a["effect"]<-.01,
                cm_help=a["effect"]>.01,cm_small=abs(a["effect"])<=.01,
                actual_up=a["gain"]>0,wrong=a["wrong"],rescued=raw["maximum"]<=1e-4,
                new_fail=a["extra"]>0,top_add=a["best_move"]>1e-10,
                top_remove=a["best_move"]<-1e-10,top_signal_more=a["induced"]>1e-10,
                top_signal_less=a["induced"]<-1e-10)


def summarize(rows,arm):
    records=[r["arms"][arm] for r in rows]
    info=[values(a) for a in records]
    return dict(n=len(rows),counts={k:sum(r[k] for r in info) for k in info[0]},
                mean_effect=fmean(a["effect"] for a in records),
                median_effect=median(a["effect"] for a in records),
                median_abs=median(abs(a["effect"]) for a in records))


def main():
    rows=[]
    hashes={}
    for i in range(20):
        file=Path(f"out/{i}.json")
        d=read(file)
        hashes[file.name]=digest(file)
        if i==0:
            weights=d["weights"]
        assert weights==d["weights"]
        rows.extend(d["rows"])
    assert len(rows)==len({(r["key"],r["seed"]) for r in rows})==160
    groups={"all":rows,"near":[r for r in rows if r["hop"]<=2],"far":[r for r in rows if r["hop"]>=3]}
    groups.update({f"seed{s}":[r for r in rows if r["seed"]==s] for s in (0,1)})
    stats={k:{arm:summarize(sub,arm) for arm in rows[0]["arms"]} for k,sub in groups.items()}
    base=stats["all"]["W1"]["counts"]
    assert (base["hurt"],base["helped"],base["wrong"],base["top_add"])==(94,60,62,61)
    pairs={}
    for a,b in [("A2","static"),("A3","static"),("A2","W1"),("A3","W1"),
                ("A3_reset","static_reset"),("A2_reset","static_reset")]:
        cells=[("_".join(r["key"].split("_")[::2]),values(r["arms"][a]),values(r["arms"][b])) for r in rows]
        pairs[f"{a}_vs_{b}"]={k:cluster(cells,k) for k in ("hurt","wrong","top_add","equal_hurt")}
    old=read(Path("a3/GENFP_WATER_A3_2026-12-12.json"))
    for s in (0,1):
        assert weights[s]["A3"]==old["weights"][str(s)]
    exposure=sum([read(Path(f"a3/eval/exposure_{s}.json")) for s in (0,1)],[])
    under=[r for r in exposure if r["affected"]>0]
    assert len(under)==943
    profile=dict(total=len(exposure),under=len(under),single=sum(r["affected"]==1 for r in under),
                 single_1_5=sum(r["affected"]==1 and 1<r["depth"]<=5 for r in under),
                 single_2_4=sum(r["affected"]==1 and 2<r["depth"]<=4 for r in under))
    result=dict(weights=weights,shards=hashes,stats=stats,pairs=pairs,cut_profile=profile)
    path=Path("GENFP_PRESSURE_RECHECK_2026-12-12.json")
    path.write_text(json.dumps(result,allow_nan=False,indent=2))
    print(digest(path))


if __name__=="__main__":
    main()

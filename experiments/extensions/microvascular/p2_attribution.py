"""Post hoc decompositions of archived synthetic paths. No weights, new actions, or solves."""
from pathlib import Path
import json
import numpy as np
from p2_results import (ROOT,DEST,sha,read,table,TOL,med,TEST,EVENTS)


def hold(gap,qmin,power,x,scale):
    passed=gap.max(1)<=TOL
    penalty=scale*np.log1p((np.maximum(gap-TOL,0.)/qmin.clip(min=.1)).max(1))
    assert np.array_equal(passed,penalty==0)
    # For a damaged case gaps contain no non-target pipe deficits.
    eff=np.log(power/power[0])
    obj=eff+penalty
    feasible=np.flatnonzero(passed)
    first=int(feasible[0]) if feasible.size else -1
    last=int(feasible[-1]) if feasible.size else -1
    stops=0<=last<15
    tv=abs(np.diff(x,axis=0)).sum(1)/2
    result=dict(first=first,last=last,stops=int(stops),t1_move=tv[0],total_move=tv.sum(),
       avg_log=float(eff[1:].mean()),avg_penalty=float(penalty[1:].mean()),
       first_exit=-1,extra_avg=None,extra_log=None,extra_penalty=None,cross_diff=None,
       terminal_penalty=penalty[-1],terminal_log=eff[-1])
    if first>=0 and not passed[first:].all():
        j=int(first+np.flatnonzero(~passed[first:])[0])
        result.update(first_exit=j,cross_diff=obj[j]-obj[j-1])
    if stops:
        # Compare full 15-step losses: the two paths agree up to the last service.
        result.update(extra_avg=float((obj[last+1:]-obj[last]).sum()/15),
            extra_log=float((eff[last+1:]-eff[last]).sum()/15),
            extra_penalty=float(penalty[last+1:].sum()/15))
        assert abs(result["extra_avg"]-result["extra_log"]-result["extra_penalty"])<1.e-10
    return result


def ratio_change(d,n,dist,lo,hi):
    free=(np.minimum(d,n)>lo+1.e-12)&(np.maximum(d,n)<hi-1.e-12)
    far=(dist>=2)
    v=np.log(d[far&free]/n[far&free])
    k,l=np.triu_indices(len(v),k=1)
    return dict(edges=int(far.sum()),eligible=len(v),pairs=len(k),
          different=int((np.abs(v[k]-v[l])>1e-9).sum()),
          range=float(np.ptp(v)) if v.size else 0.,
          absolute=int((abs(d-n)[far]>1e-12).sum()))


def main():
    data=read(ROOT/"synthetic.json")
    with np.load(ROOT/"geometry.npz") as fp:
        geom=dict(fp)
    scale=read(ROOT/"events.json")["scale"]
    rows,df,matching=[],[],[]
    for file,h in data["files"].items():
        path=ROOT/"scores"/file
        assert sha(path)==h
        with np.load(path) as fp:
            info=json.loads(str(fp["meta"]))
            split=info["split"]
            if split=="val_20":
                continue
            z={name:fp[name] for name in fp.files if name.endswith(("_x","_Q","_power","_cap_deficit","_beta"))}
        raw=split.removeprefix("event_")
        group="event" if split in EVENTS else ("main" if split in TEST else "equal")
        for j,graph in enumerate(info["keys"]):
            off=j if group!="event" else data["setup"][split]["events"][j]["graph_idx"]
            assert graph==data["setup"][raw]["keys"][off]
            meta=dict(group=group,split=split,index=j,graph=graph,arm=info["label"],seed=info["seed"])
            qmin=geom[raw+"_qmin"][off]
            for side in ("D","N","M"):
                if side+"_x" not in z:
                    continue
                x,flow,power,gap=(z[side+"_"+a][:,j] for a in ("x","Q","power","cap_deficit"))
                np.testing.assert_allclose(gap,np.maximum(0.,qmin-abs(flow)),rtol=0,atol=1e-10)
                r=hold(gap,qmin,power,x,scale)
                r.update(beta0=z[side+"_beta"][0,j],beta_end=z[side+"_beta"][-1,j])
                rows.append(dict(**meta,side=side,**r))
            if group=="event":
                continue
            dist,lo,hi=(geom[raw+"_"+k][off] for k in ("dist","lo","hi"))
            d,n=z["D_x"][1,j],z["N_x"][1,j]
            df.append(dict(**meta,**ratio_change(d,n,dist,lo,hi)))
            for t in range(1,16):
                service={k:z[k+"_cap_deficit"][t,j].max()<=TOL for k in "DN"}
                lower={k:z[k+"_power"][t,j]<z[k+"_power"][0,j]*(1-1e-8) for k in "DN"}
                matching.append(dict(**meta,t=t,d_ok=int(service["D"]),n_ok=int(service["N"]),
                    d_low=int(lower["D"]),n_low=int(lower["N"]),
                    success=int(all(service.values()) and all(lower.values()))))
    table("decomposition.csv",rows)
    table("remote.csv",df)
    table("pair_steps.csv",matching)
    result={"input":sha(ROOT/"synthetic.json"),"geometry":sha(ROOT/"geometry.npz"),
            "weight":scale,"code":sha(Path(__file__))}
    for tag in ("main","equal","event"):
        for arm in sorted({v["arm"] for v in rows}):
            cohort=[v for v in rows if v["arm"]==arm and v["group"]==tag]
            if not cohort:
                continue
            out={}
            for side in sorted({v["side"] for v in cohort}):
                sub=[v for v in cohort if v["side"]==side]
                fails=[v for v in sub if v["stops"]]
                cross=[v for v in sub if v["first_exit"]>=0]
                out[side]=dict(n=len(sub),stops=len(fails),missed=sum(v["last"]<0 for v in sub),
                    first_exit=len(cross),first_drop=sum(int(v["cross_diff"]<0) for v in cross),
                    exit_t=med([v["first_exit"] for v in cross]),
                    last_t=med([v["last"] for v in fails]),
                    path_favors_violation=sum(v["extra_avg"]<0 for v in fails),
                    median_extra=med([v["extra_avg"] for v in fails]),
                    median_after_eff=med([v["extra_log"] for v in fails]),
                    median_after_pen=med([v["extra_penalty"] for v in fails]),
                    t1_move=med([v["t1_move"] for v in sub]),
                    move=med([v["total_move"] for v in sub]),
                    beta0=med([v["beta0"] for v in sub]),beta_end=med([v["beta_end"] for v in sub]))
            if tag!="event":
                samples=[v for v in df if v["group"]==tag and v["arm"]==arm]
                out["remote"]={k:sum(v[k] for v in samples) for k in ("edges","eligible","absolute","different","pairs")}
                out["remote"]["max_range"]=max(v["range"] for v in samples)
                out["remote"]["median_range"]=med([v["range"] for v in samples if v["pairs"]])
                timeline=[v for v in matching if v["group"]==tag and v["arm"]==arm]
                out["joint"]=[sum(v["success"] for v in timeline if v["t"]==i) for i in range(1,16)]
            result[tag+"/"+arm]=out
    with (DEST/"post.json").open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False,indent=1)
    for arm in ("joint","contrast","damage","damage_cond"):
        m=result["main/"+arm]
        print(arm,m["joint"],m["remote"])
        for row in (m["D"],m["N"],result["event/"+arm]["D"]):
            print(row["stops"],row["path_favors_violation"],row["median_extra"],row["t1_move"],row["move"])


if __name__=="__main__":
    main()

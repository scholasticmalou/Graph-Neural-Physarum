"""Diagnose an early efficiency deficit and a loss of recovery without new proposals."""
from collections import defaultdict
from p2_feedback_review import review
from p2_adapt_stats import HOME, STEM, ARCHIVE, np
import csv
from pathlib import Path
from p2_feedback_review import digest
from p2_adapt_stats import read

SIDES = ("D","N","event")
T = defaultdict(list)


def panels(home,key):
    paths = (home/"release").glob(key+"[01]_*.npz")
    result = {}
    for path in sorted(paths):
        seed = int(path.name[len(key)])
        with np.load(path) as z:
            for k in z:
                block,name = k.split("/")
                if name in ("power_t","margin","ok","moves","gap_t","theta","alpha","planned",
                            "pred","actual_pred","unmet_t","targets"):
                    result.setdefault((seed,block),{})[name]=z[k]
    assert len(result)==30
    return {side:{k:np.concatenate([r[k] for (_,tag),r in sorted(result.items())
                 if tag.endswith("_"+side)],axis=-1) for k in list(result.values())[0]} for side in SIDES}


def first_day(data):
    for arm,entry in data.items():
        D,N = entry["D"],entry["N"]
        served = D["ok"] & N["ok"]
        d,n = (r["power_t"]/r["power_t"][:1] for r in (D,N))
        win = served & (d<1-1e-8) & (n<1-1e-8)
        not_first = ~win[1]
        for t in range(1,16):
            T["EARLY"].append(dict(arm=arm,t=t,n=win.shape[1],miss=int(not_first.sum()),
                pair=win[t].sum(),recovered=win[t,not_first].sum(),ever=win[1:t+1,not_first].any(0).sum(),
                D_ok=D["ok"][t].sum(),N_ok=N["ok"][t].sum(),
                D_mean_pct=100*(d[t].mean()-1.),N_mean_pct=100*(n[t].mean()-1.),
                D_miss_median_pct=100*(np.median(d[t,not_first])-1.) if not_first.any() else None,
                D_miss_max_pct=100*(d[t,not_first].max()-1.) if not_first.any() else None))
    h,l=data["global_heads"]["event"],data["global_live"]["event"]
    assert np.array_equal(h["ok"][0],l["ok"][0])
    assert np.array_equal(h["power_t"][0],l["power_t"][0])
    a,b=h["ok"].any(0),l["ok"].any(0)
    for label,keep in [("all",np.ones_like(a)),("heads_only",a&~b),
                       ("live_only",b&~a),("both",a&b),("neither",~a&~b)]:
        for arm,packet in [("global_live",l),("global_heads",h)]:
            ok=packet["ok"][:,keep]
            p=packet["power_t"][:,keep]
            if not p.size:
                continue
            for t in range(1,16):
                low = packet["margin"][t-1,keep]
                after = packet["margin"][t,keep]
                pred = packet["actual_pred"][t-1,keep]
                med = lambda k: np.median(packet[k][t-1,keep])
                T["RECOVERY"].append(dict(group=label,arm=arm,t=t,n=ok.shape[1],
                    ok=ok[t].sum(),ever=ok[:t+1].any(0).sum(),new=(ok[t]&~ok[t-1]).sum(),
                    exit=(ok[t-1]&~ok[t]).sum(),up=(after>low).sum(),predicted_up=(pred>low).sum(),
                    false_up=((pred>low)&(after<=low)).sum(),gap_med=np.median(packet["gap_t"][t,keep]),
                    margin_med=np.median(after),power_med_pct=100*np.median(p[t]/p[0]-1.),
                    planned_pct=100*med("planned"),TV_pct=100*med("moves"),theta=med("theta"),
                    alpha=med("alpha"),unmet_med=np.median(packet["unmet_t"][t,keep])))


def material():
    path = HOME/"routing_full/components.csv"
    cert = read(path.with_name("complete.json"))
    assert cert["csv"]==digest(path) and cert["parent"]==digest(HOME/"release/complete.json")
    assert cert["source"]==digest(Path(__file__).with_name("p2_adapt_routing.py"))
    with path.open(encoding="utf8") as fp:
        data = list(csv.DictReader(fp))
    assert len(data)==2*446*15 and cert["drop_error"]<1.e-9
    for arm in ("global_heads","global_live"):
        for group in ("all","heads_only","both","neither"):
            for start,stop in [(1,1),(2,5),(6,10),(11,15)]:
                rows = [r for r in data if r["arm"]==arm and group in ("all",r["group"])
                        and start<=int(r["t"])<=stop]
                col = lambda field:np.asarray([float(r[field]) for r in rows])
                means = {k:col(k).mean() for k in ("base","mixture","placement","remainder","handoff",
                         "change","spend","to_def","cut_def","to_target","least_net","cap_net","replace","own","network")}
                assert abs(means["own"]+means["network"]+means["handoff"]-means["change"])<1e-9
                T["ROUTE"].append(dict(arm=arm,group=group,start=start,end=stop,n=len(rows),**means,
                    unique=(col("weak_count")==1).sum(),added=(col("least_net")>1e-12).sum(),
                    lost_after_adding=((col("least_net")>1e-12)&(col("own")+col("network") < -1e-12)).sum(),
                    slope_s_up=(col("slope_s")>0).sum(),slope_f_up=(col("slope_f")>0).sum()))


def write(dest,stem):
    for name,items in T.items():
        with (dest/(stem+"_"+name+".csv")).open("w",newline="",encoding="utf8") as f:
            w=csv.DictWriter(f,fieldnames=items[0].keys(),lineterminator="\n")
            w.writeheader()
            w.writerows(items)


if __name__=="__main__":
    review(HOME,HOME/"report",STEM)
    data={k:panels(HOME,k) for k in ("global_heads","global_live","old_live","old_heads")}
    data.update({k:panels(ARCHIVE,k) for k in ("ref","brake","both")})
    first_day(data)
    material()
    write(HOME/"report",STEM)

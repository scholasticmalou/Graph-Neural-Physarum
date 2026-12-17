"""Paired closed-loop accounting over sealed material paths. Pure NumPy, no fresh solve."""
import csv
import hashlib
import json
import math
from collections import Counter,defaultdict
from pathlib import Path
from statistics import fmean,median
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/"archive/sec_y_loop_20261214"
P=ROOT/"archive/absolute_service_20261214"
PC=ROOT/"archive/path_binding_20261214"
ARMS=("plain0","plainA","plainB","sec0","secA","secB","secC")
TOL=1.e-4


def read(f):
    return json.loads(f.read_bytes())


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def table(name,rows):
    with (DEST/name).open("x",encoding="utf-8",newline="") as fp:
        f=csv.DictWriter(fp,fieldnames=list(rows[0]))
        f.writeheader()
        f.writerows(rows)


def tv(x):
    return .5*abs(x).sum(-1)


def trajectory(meta,arm,pack,j):
    mask=pack["target"][j]
    room=pack["room"][:,j,mask]
    cost=pack["power"][:,j]
    bad=room < -TOL
    gap=np.maximum(0.,-room.min(1))
    ok=~bad.any(1)
    loss=bad[1:] & ~bad[:-1]
    ix=np.flatnonzero(ok)
    first=int(ix[0]) if ix.size else -1
    cross=ok[:-1] & ~ok[1:]
    x=pack["x"][:,j]
    probed=pack["pred"][:,j]
    choice=pack["choice"][:,j]
    checked=np.isfinite(probed[:,0])
    warn=checked & (probed[:,0] < -TOL)
    revisit=choice==4
    assert np.array_equal(checked, ok[:-1] & (arm[-1]!="0"))
    assert np.array_equal(warn,choice!=1)
    assert (ok[1:][choice==0]).all()
    assert (cost>0).all()
    # A hold is not a verified full proposal. Compare truth only for executed candidates.
    events=[]
    for t in np.flatnonzero(checked):
        code=int(choice[t])
        move=pack["offer"][t,j]-x[t]
        retry=pack["second"][t,j]-x[t]
        direction=None
        if np.isfinite(probed[t,3]) and min(tv(move),tv(retry))>1.e-12:
            direction=float(tv(retry/tv(retry)-move/tv(move)))
        def value(v):
            return float(v) if np.isfinite(v) else None
        events.append(dict(**meta,arm=arm,step=int(t+1),choice=code,
            current=float(room[t].min()),full=value(probed[t,0]),half=value(probed[t,1]),
            quarter=value(probed[t,2]),second=value(probed[t,3]),direction=direction,
            predicted=value(probed[t,code-1]) if code else None,
            realized=float(room[t+1].min()),failed=int(not ok[t+1]),
            move=float(tv(move)),done=float(tv(x[t+1]-x[t])),power=float(cost[t+1])))
    row=dict(**meta,arm=arm,first=first,t1=int(ok[1]),t3=int(ok[3]),ok=int(ok[-1]),
        ever=int(first>=0),held=int(first>=0 and not cross.any()),returned=int(ok[-1] and cross.any()),
        lost=int(not ok[-1] and first>=0),never=int(first<0),exits=int(cross.sum()),
        harmed=int(loss.any(0).sum()),loss=int(loss.sum()),area=float(gap[1:].sum()),
        end_gap=float(gap[-1]),clean=int(ok[-1] and not (bad[1:] & ~bad[0]).any()),
        power=float(cost[-1]),start=float(cost[0]),p3=float(cost[3]),
        first_power=float(cost[first]) if first>=0 else None,
        maintained3=int(ok[3:].all()),saved3=int(ok[3:].all() and np.log(cost[3]/cost[-1])>1.e-8),
        move=float(tv(np.diff(x,axis=0)).sum()),net=float(tv(x[-1]-x[0])),
        eligible=int(ok[:-1].sum()),warnings=int(warn.sum()),fired=int(warn.any()),
        hold=int((choice==0).sum()),half=int((choice==2).sum()),quarter=int((choice==3).sum()),
        revised=int(revisit.sum()),fail_after_partial=int(((choice>=2)&~ok[1:]).sum()),
        first_alarm=int(np.flatnonzero(warn)[0]+1) if warn.any() else -1,
        states="".join(map(str,ok.astype(int))))
    assert row["ok"]==row["held"]+row["returned"]
    return row,events


def totals(rows):
    out={k:sum(r[k] for r in rows) for k in ("ok","ever","held","returned","lost","never","t1","t3",
        "exits","harmed","loss","clean","eligible","warnings","fired","hold","half","quarter",
        "revised","fail_after_partial","saved3","maintained3")}
    out.update(n=len(rows),repeat=out["warnings"]-out["fired"])
    out["warn_pct"]=100*out["warnings"]/out["eligible"] if out["eligible"] else None
    for k in ("area","end_gap","move","net"):
        out[k]=fmean(r[k] for r in rows)
    for tag,ref,select in (("both3","p3",lambda r:r["t3"] and r["ok"]),
                           ("kept3","p3",lambda r:r["maintained3"]),
                           ("first","first_power",lambda r:0<=r["first"]<15 and r["ok"])):
        s=[math.log(r["power"]/r[ref]) for r in rows if select(r)]
        out[tag]=dict(n=len(s),pct=100*math.expm1(fmean(s)) if s else None)
    return out


def compare(x,y):
    order=sorted(x)
    assert order==sorted(y)
    groups=defaultdict(list)
    for key in order:
        v,w=x[key],y[key]
        assert v["start"]==w["start"]
        both=v["ok"]*w["ok"]
        main=v["t3"]*w["t3"]
        sustained=v["maintained3"]*w["maintained3"]
        groups[v["key"]].append([1,w["ok"]-v["ok"],w["held"]-v["held"],w["area"]-v["area"],
            both,both*math.log(w["power"]/v["power"]),main,main*(w["saved3"]-v["saved3"]),
            main*both, sustained,w["ok"]*(1-v["ok"]),v["ok"]*(1-w["ok"]),
            *[condition*math.log(z["power"]/z["p3"]) for condition in (main*both,sustained) for z in (v,w)],
            both*int(w["power"]<v["power"])])
    data=np.array([np.sum(group,axis=0) for group in groups.values()])
    n=len(data)
    assert n==200
    weight=np.random.default_rng(1214).multinomial(n,np.full(n,1/n),size=5000)
    all_v=np.vstack([data.sum(0),weight@data])
    def stat(col,den=0,kind="rate"):
        ok=all_v[:,den]>0
        if not ok[0]:
            return None
        val=all_v[ok,col]/all_v[ok,den]
        if kind=="log":
            val=np.expm1(val)
        if kind!="m":
            val*=100
        return dict(value=float(val[0]),ci=np.quantile(val[1:], [.025,.975]).tolist())
    result=dict(n=len(x),common=int(all_v[0,4]),only_right=int(all_v[0,10]),only_left=int(all_v[0,11]),
        cheaper=int(all_v[0,16]),ok=stat(1),held=stat(2),area=stat(3,0,"m"),
        power=stat(5,4,"log"),joint3=int(all_v[0,6]),saved3=stat(7,6))
    for tag,j,den in (("both3",12,8),("kept3",14,9)):
        all_v=np.column_stack((all_v,all_v[:,j+1]-all_v[:,j]))
        result[tag]=dict(n=int(all_v[0,den]),left=stat(j,den,"log"),right=stat(j+1,den,"log"),
                         change=stat(-1,den,"log"))
    return result

def gradients():
    manifest=read(DEST/"gradients.json")
    rows=[]
    clocks=Counter()
    for f,d in manifest["files"].items():
        path=DEST/"grads"/f
        assert sha(path)==d
        m=read(path)
        assert m["stamp"]==manifest["stamp"]
        v={k:m[k] for k in ("arm","seed","checkpoint","task","head","index","seconds")}
        v.update(m["norms"])
        for i,key in enumerate(("relative","absolute","loose","normal")):
            v["loss_"+key]=m["losses"][i]
        for k,rec in m["comparisons"].items():
            for t,val in rec.items():
                v[k+"_"+t]=val
                if t in ("loose","normal","eff"):
                    v[k+"_angle_"+t]=math.degrees(math.acos(np.clip(val,-1.,1.))) if val is not None else None
        clocks.update(m["meters"])
        rows.append(v)
    def stats(items):
        def rms(key):
            return math.sqrt(fmean(r[key]**2 for r in items))
        data=dict(n=len(items))
        for k in ("loose","normal","eff","relative","absolute"):
            data[k]=dict(median=median(x[k] for x in items),rms=rms(k),active=sum(x[k]>0 for x in items))
            if k in ("relative","absolute"):
                z=data[k]
                z.update(rms_ratio=rms(k)/rms("eff") if rms("eff") else None,
                         above_clip=sum(x[k+"_total"]>1 for x in items))
                for target in ("loose","normal","eff"):
                    live=[x for x in items if x[k+"_"+target] is not None]
                    if not live:
                        z[target]=dict(pairs=0)
                        continue
                    cs=[x[k+"_"+target] for x in live]
                    # A negative dot product with the combined raw loss gradient
                    # means its infinitesimal negative-gradient step hurts this term.
                    z[target]=dict(pairs=len(cs),negative=sum(v<0 for v in cs),median_cos=median(cs),
                        median_degrees=median(x[k+"_angle_"+target] for x in live),
                        median_ratio=median(x[k]/x[target] for x in live))
                z["opposes_eff"]=sum(x["eff"]>0 and x[k+"_eff"] is not None and
                    x[k]*x[k+"_eff"] < -x["eff"] for x in items)
        return data
    groups={}
    for arm in ("sec","plain"):
        for c in ("init","old","p0"):
            for task in ("all","tight","wide"):
                for head in ("all","0","1"):
                    for seed in ("all","0","1"):
                        v=[x for x in rows if x["arm"]==arm and x["checkpoint"]==c and
                           task in ("all",x["task"]) and head in ("all",str(x["head"])) and
                           seed in ("all",str(x["seed"]))]
                        groups["/".join([arm,c,task,head,seed])]=stats(v)
    assert len(rows)==384
    table("grad.csv",rows)
    return dict(slices=groups,cost=clocks,seconds=sum(r["seconds"] for r in rows))


def main():
    locked=read(DEST/"runs.json")
    assert len(locked["files"])==2100
    meta=read(P/"evaluated.json")
    clocks=defaultdict(Counter)
    times=defaultdict(list)
    rows,events=[],[]
    for name,signature in locked["files"].items():
        path=DEST/"runs"/name
        i,task,sd,arm=path.stem.split("_")
        assert sha(path)==signature
        hdr=P/"eval"/(i+".json")
        assert sha(hdr)==meta["files"][i]
        rec=read(hdr)
        with np.load(path) as z:
            pkt=dict(z)
        assert json.loads(str(pkt.pop("stamp")))==locked["stamp"]
        clock=json.loads(str(pkt.pop("ledger")))
        clocks[arm].update(clock)
        times[arm].append(1000*(clock["original_seconds"]+clock["guard_seconds"])/120)
        for j,key in enumerate(rec["keys"]):
            v=dict(key=key,tag=rec["tag"],head=rec["head"],size=rec["split"].split("_")[-1],
                   task=task,seed=int(sd),panel=int(i),offset=j)
            r,e=trajectory(v,arm,pkt,j)
            rows.append(r)
            events.extend(e)
    assert len(rows)==16800
    cost={}
    for arm,c in clocks.items():
        assert c["run_nominal_calls"]==4500 and c["prefix_nominal_calls"]==1000
        assert c["run_other_calls"]+c["prefix_other_calls"]==2750 and c["terminal_total_calls"]==300
        r=[x for x in rows if x["arm"]==arm]
        expected=sum(x["eligible"] for x in r) if not arm.endswith("0") else 0
        assert c["graphs_0"]==expected and c["systems_0"]==expected*2
        cost[arm]=dict(raw=dict(c),policy_ms=1000*(c["original_seconds"]+c["guard_seconds"])/36000,
                       median_batch_graph_ms=median(times[arm]),extra_ms=1000*c["guard_seconds"]/36000,
                       linear_extra=sum(c[f"systems_{k}"] for k in range(4)),
                       linear_base=c["run_native_sec_systems"],linear_history=c["prefix_native_sec_systems"])
    metrics,diagnostic={},{}
    for task in ("wide","tight","nominal"):
        metrics[task]={}
        diagnostic[task]={}
        events0=[v for v in events if v["task"]==task]
        for arm in ARMS:
            logs=[v for v in events0 if v["arm"]==arm]
            if not logs: continue
            used=[v for v in logs if v["choice"]]
            second=[v for v in logs if v["choice"]==4]
            errors=[abs(v["predicted"]-v["realized"]) for v in used]
            d=[v["direction"] for v in second if v["direction"] is not None]
            diagnostic[task][arm]=dict(screened=len(logs),accepted=len(used),
                failures=Counter(str(v["choice"]) for v in used if v["failed"]),
                mae=fmean(errors),p95=float(np.quantile(errors,.95)),max_error=max(errors),
                max_miss=max([-v["realized"] for v in used if v["failed"]],default=0),
                turn_median=median(d) if d else None,turned=sum(v>1.e-8 for v in d))
        sample=[r for r in rows if r["task"]==task]
        slices={"all":sample}
        for field in ("seed","head"):
            for val in (0,1):
                slices[f"{field}{val}"]=[r for r in sample if r[field]==val]
        for head in (0,1):
            for size in ("id","ood"):
                slices[f"{size}{head}"]=[r for r in sample if r["size"]==size and r["head"]==head]
        for tag,sub in slices.items():
            record={arm:totals([v for v in sub if v["arm"]==arm]) for arm in ARMS}
            if tag=="all":
                paired={arm:{(v["key"],v["head"],v["seed"]):v for v in sub if v["arm"]==arm}
                        for arm in ARMS}
                for left,right in (("plain0","plainA"),("plain0","plainB"),("sec0","secA"),
                    ("sec0","secB"),("sec0","secC"),("plain0","sec0"),("plainA","secA"),
                    ("plainB","secB"),("plainA","plainB"),("secA","secB"),("secA","secC"),("secB","secC")):
                    record[left+"_to_"+right]=compare(paired[left],paired[right])
            metrics[task][tag]=record
        print(task,[(k,metrics[task]["all"][k]["ok"]) for k in ARMS],flush=True)
    grads=gradients()
    table("paths.csv",rows)
    table("alerts.csv",[e for e in events if e["choice"]!=1])
    table("misses.csv",[e for e in events if e["failed"]])
    assert metrics["wide"]["all"]["sec0"]["ok"]==716 and metrics["wide"]["all"]["plain0"]["ok"]==706
    assert all(metrics["nominal"]["all"][k]["warnings"]==0 for k in ARMS)
    data=dict(loop=metrics,calibration=diagnostic,cost=cost,gradient=grads,
        code=sha(Path(__file__)),files={f:sha(DEST/f) for f in ("runs.json","gradients.json","paths.csv","alerts.csv","misses.csv","grad.csv")})
    with (DEST/"summary.json").open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=1,allow_nan=False)
    print("VERIFIED",len(rows),len(events),len(grads["slices"]))


if __name__=="__main__":
    main()

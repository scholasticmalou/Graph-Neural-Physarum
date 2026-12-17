"""Independent synthetic receipt: reproject archived logits in NumPy and reconcile all outcomes."""
from pathlib import Path
import sys
import csv
import json
import numpy as np
from collections import Counter,defaultdict

from p2_gate_stats import ROOT,DEST,PREV,TEST,EVENTS,NEW,ALL,TOL,sha,read,table,clustered,med,pct
from p2_attribution import ratio_change,hold

STATS=Path(sys.argv[4]).resolve()


def rows(name):
    with (STATS/(name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def project(x,a,lo,hi):
    # KKT by bracketing the scale of x exp(a), independent of the log-domain torch operator.
    weight=x*np.exp(a)
    lower=np.zeros_like(weight[...,:1])
    upper=1/np.where(weight>0,weight,np.inf).min(-1,keepdims=True)
    for _ in range(64):
        mid=(lower+upper)*.5
        small=np.clip(weight*mid,lo,hi).sum(-1,keepdims=True)<1
        lower=np.where(small,mid,lower)
        upper=np.where(small,upper,mid)
    y=np.clip(weight*mid,lo,hi)
    np.testing.assert_allclose(y.sum(-1),1.,rtol=0,atol=1.e-12)
    return y


def tv(a):
    return abs(a).sum(-1)*.5


def gate_rows(z,side,lo,hi,info):
    def get(k):
        return z[side+"_"+k]
    x,valid,w,v,g=map(get,("x","valid","shared","raw","gate"))
    target,qmin,q,deficit,power=map(get,("tgt","qmin","Q","cap_deficit","power"))
    np.testing.assert_array_equal(valid,lo>0)
    np.testing.assert_allclose(np.maximum(qmin-abs(q),0)*target,deficit,atol=1.e-12,rtol=0)
    gap=deficit.max(2)
    m=(abs(q[:-1])-qmin)/np.maximum(.1,qmin)
    mean=(g*valid).sum(2,keepdims=True)/valid.sum(1,keepdims=True)
    score=3*np.tanh(w+g*v)
    avg=3*np.tanh(w+mean*v)
    base=3*np.tanh(w)
    half=3*np.tanh(w+.5*v)
    full=project(x[:-1],score,lo,hi)
    err=float(abs(full-x[1:]).max())
    assert err<1.e-12
    alts={}
    for tag,a in (("mean",avg),("off",base)):
        alt=project(x[:-1],a,lo,hi)
        np.testing.assert_allclose(tv(full-alt),get(tag+"_tv"),atol=1.e-12,rtol=0)
        np.testing.assert_allclose(tv(alt-x[:-1]),get(tag+"_move"),atol=1.e-12,rtol=0)
        alts[tag]=alt
    std=[np.std(z,axis=-1,where=valid) for z in (score-base,half-base,score-half,avg-half,score-avg)]
    for j,graph in enumerate(info["keys"]):
        ok=gap[:,j]<=TOL
        first=int(ok.argmax()) if ok.any() else 16
        tmin=m[:,j,target[j]].min(1)
        event=info["split"] in EVENTS
        for t in range(15):
            mask=valid[j]
            eligible=target[j]&(m[t,j]<=.02)
            spare=target[j]&(m[t,j]>=.1)
            y=full[t,j]
            observed=g[t,j,mask]
            d=score[t,j]-avg[t,j]
            share=y-alts["mean"][t,j]
            def diff(a):
                if not eligible.any() or not spare.any():
                    return None
                return a[eligible].mean()-a[spare].mean()
            def local(a):
                return a[eligible].mean() if eligible.any() else None
            # This partition of the *readout* is an identity, not another action or solve.
            yield dict(arm=info["label"],seed=info["seed"],split=info["split"],index=j,graph=graph,
                 side=side,t=t,g=observed.mean(),gmin=observed.min(),gmax=observed.max(),
                 early=int(t<3 and tmin[t]>=.10),late=int(t>=8 and ok[t] and tmin[t]<=.02),
                 acute=int(event and t<first),fresh=int(event and t==first),
                 relapse=int(event and t>first and not ok[t]),ok=int(ok[t]),next_ok=int(ok[t+1]),
                 lost=int(ok[t] and not ok[t+1]),bad_area=gap[t+1,j],margin=tmin[t],
                 p=power[t+1,j],p0=power[0,j],mean_good=int(get("mean_gap")[t,j]<=TOL),
                 off_good=int(get("off_gap")[t,j]<=TOL),
                 g_diff=diff(g[t,j]),condition_diff=diff(score[t,j]-base[t,j]),spatial_diff=diff(d),
                 material_diff=diff(share),fragile_mass=share[eligible].sum() if eligible.any() else None,
                 fragile_positive=local(share>1.e-12),fragile_bound=local((y<=lo[j]+1.e-12)|(y>=hi[j]-1.e-12)),
                 full_std=std[0][t,j],fixed_std=std[1][t,j],adapt_std=std[2][t,j],
                 uniform_std=std[3][t,j],local_std=std[4][t,j],
                 grad_ratio=np.mean(abs(v[t,j,mask])*(1-observed)),sigmoid_slope=(observed*(1-observed)).min(),
                 mean_distance=tv(share),off_distance=tv(y-alts["off"][t,j]),step=tv(y-x[t,j]),
                 off_step=get("off_move")[t,j],error=err)


def physical(manifest):
    scale=read(PREV/"events.json")["scale"]
    with np.load(PREV/"geometry.npz") as f:
        geometry=dict(f)
    moves,remote,history=[],[],[]
    for name,h in manifest["files"].items():
        path=ROOT/"scores"/name
        assert h==sha(path)
        with np.load(path) as f:
            meta=json.loads(str(f["meta"]))
            split=meta["split"]
            if split not in (*TEST,*EVENTS):
                continue
            z=dict(f)
        a,s=meta["label"],meta["seed"]
        parent=split.removeprefix("event_")
        idx=[r["graph_idx"] for r in manifest["setup"][split]["events"]] if split in EVENTS else list(range(len(meta["keys"])))
        dist,lo,hi,qmin=(geometry[parent+"_"+k][idx] for k in ("dist","lo","hi","qmin"))
        for side in ("D",) if split in EVENTS else ("D","N","M"):
            np.testing.assert_array_equal(qmin,z[side+"_qmin"])
            moves.extend(gate_rows(z,side,lo,hi,meta))
        for j,graph in enumerate(meta["keys"]):
            assert graph==manifest["setup"][parent]["keys"][idx[j]]
            key=dict(arm=a,seed=s,graph=graph,split=split,index=j)
            if split in TEST:
                remote.append(dict(**key,**ratio_change(z["D_x"][1,j],z["N_x"][1,j],dist[j],lo[j],hi[j])))
            for side in ("D",) if split in EVENTS else ("D","N","M"):
                gap,power,x=(z[side+"_"+k][:,j] for k in ("cap_deficit","power","x"))
                r=hold(gap,qmin[j],power,x,scale)
                history.append(dict(**key,side=side,**r))
    assert len(moves)==15*(120+79)*4 and len(history)==len(moves)//15 and len(remote)==160
    table("effects.csv",moves)
    table("remote.csv",remote)
    table("tails.csv",history)
    return moves,remote,history


def decompose(block):
    r=dict(n=len(block),graphs=len({v["graph"] for v in block}))
    for k in ("full_std","fixed_std","adapt_std","uniform_std","local_std","mean_distance","off_distance",
              "step","off_step","grad_ratio","g"):
        r[k]=float(np.mean([v[k] for v in block]))
    r["min_slope"]=float(min(v["sigmoid_slope"] for v in block))
    r["at_risk"]=sum(v["lost"] for v in block)
    r["good"]=sum(v["next_ok"] for v in block)
    r["off"]=sum(v["off_good"] for v in block)
    r["mean"]=sum(v["mean_good"] for v in block)
    for k in ("g_diff","condition_diff","spatial_diff","material_diff","fragile_mass","fragile_positive","fragile_bound"):
        b=[v for v in block if v[k] is not None]
        if not b:
            continue
        r[k]=dict(n=len(b),mean=float(np.mean([v[k] for v in b])),median=med([v[k] for v in b]),
                  pos=sum(int(v[k]>1.e-12) for v in b),
                  scaled100=clustered([v["graph"] for v in b],[v[k] for v in b]))
    return r


def stages(moves,remote,history):
    out={}
    for arm in NEW:
        rows=[r for r in moves if r["arm"]==arm]
        cells=[r for r in remote if r["arm"]==arm]
        out[arm+"/far"]={k:sum(r[k] for r in cells) for k in ("edges","eligible","absolute","pairs","different")}
        for tag in ("D","N","M","events","DN"):
            def matches(r):
                return r["arm"]==arm and (tag=="events" if r["split"] in EVENTS else r["side"] in tag)
            panel=[v for v in rows if matches(v)]
            selected={"all":panel,"initial":[r for r in panel if not r["t"]],
                      "lost":[r for r in panel if r["lost"]]}
            if tag in ("DN","D","N"):
                for k in ("early","late"):
                    selected[k]=[r for r in panel if r[k]]
            if tag=="events":
                for k in ("acute","relapse","fresh"):
                    selected[k]=[r for r in panel if r[k]]
                selected["protected"]=[r for r in panel if r["ok"]]
            for name,b in selected.items():
                if not b:
                    continue
                out[arm+"/"+tag+"/"+name]=decompose(b)
            late=[v for v in history if matches(v) and v["stops"]]
            out[arm+"/"+tag+"/loss"]=dict(n=len(late),prefer_hold=sum(int(v["extra_avg"]>0) for v in late),
                 first_exit=med([v["first_exit"] for v in late]),avg=med([v["extra_avg"] for v in late]))
    return out


def verify_paths():
    traces=rows("steps")
    full=rows("paths")
    pairs=rows("pairs")
    scores=read(STATS/"results.json")["scores"]
    by_id=defaultdict(list)
    def identity(v):
        return (v["arm"],v["seed"],v["split"],v["index"],v["side"])
    for row in traces:
        by_id[identity(row)].append(row)
    assert len(by_id)==len(full)
    outcomes={}
    for v in full:
        key=identity(v)
        states=by_id[key]
        assert [int(x["t"]) for x in states]==list(range(16))
        flag="".join("1" if float(u["gap"])<=TOL else "0" for u in states)
        assert flag==v["states"] and flag[-1]==v["ok"]
        assert int(v["held"])==int("1" in flag and "10" not in flag)
        assert flag.find("1")==int(v["first"])
        outcomes[key]=[flag[k]=="1" and float(states[k]["power"])<float(v["p0"])*(1.-1.e-8)
                       for k in range(16)]
    out={}
    for a in ALL:
        main=[v for v in pairs if v["split"] in TEST and v["arm"]==a]
        event=[v for v in full if v["split"] in EVENTS and v["arm"]==a]
        assert len(main)==80 and len(event)==158
        for v in main:
            for t in (1,15):
                outcome=all(outcomes[a,v["seed"],v["split"],v["index"],side][t] for side in "DN")
                assert int(outcome)==int(v["own"+str(t)])
        both_by_seed=defaultdict(list)
        for v in main:
            both_by_seed[v["graph"]].append(int(v["own15"]))
        events_by_seed=defaultdict(list)
        for v in event:
            events_by_seed[v["split"],v["index"]].append(int(v["ok"]))
        def tally(groups):
            assert all(len(vals)==2 for vals in groups.values())
            return dict(both=sum(all(v) for v in groups.values()),either=sum(any(v) for v in groups.values()))
        ever=[v for v in event if v["ever"]=="1"]
        lost=[v for v in ever if v["held"]=="0"]
        lag=[v["states"][int(v["first"]):].index("0") for v in lost]
        main_loss=[v for v in main if v["own1"]=="1" and v["own15"]=="0"]
        transient=[v for v in main if v["own1"]=="0" and v["own15"]=="1"]
        out[a]=dict(main=tally(both_by_seed),event=tally(events_by_seed),lost=len(main_loss),
          new=len(transient),service_lost=sum(int(v["both15"]=="0") for v in main_loss),
          held_both=sum(int(v["bothheld"]) for v in main),ever=len(ever),relapsed=len(lost),
          terminal_after_first=sum(int(v["ok"]=="0") for v in ever),
          recovery_lag=med(lag),lag1=lag.count(1),lag2=lag.count(2),lag3plus=sum(n>=3 for n in lag))
        for name,values,cols in (("main/pair",main,("own1","own15","both15")),
                                 ("events/D",event,("ok","held","ever","t5","t10"))):
            assert all(sum(int(v[col]) for v in values)==scores[f"{name}/{a}/all"][col] for col in cols)
    return out


if __name__=="__main__":
    data=read(STATS/"results.json")
    assert data["inputs"]==sha(ROOT/"synthetic.json")
    assert data["source"]==sha(Path(__file__).with_name("p2_gate_stats.py"))
    for k,v in data["files"].items():
        assert sha(STATS/k)==v
    manifest=read(ROOT/"synthetic.json")
    moves,remote,history=physical(manifest)
    checks=dict(program=sha(Path(__file__)),stats=sha(STATS/"results.json"),
                geometry=sha(PREV/"geometry.npz"),profiles=stages(moves,remote,history),
                outcomes=verify_paths(),max_error=max(v["error"] for v in moves),count=len(moves),
                files={p.name:sha(p) for p in DEST.glob("*.csv")})
    with (DEST/"checks.json").open("x",encoding="utf8") as f:
        json.dump(checks,f,allow_nan=False,indent=1)
    print("VERIFIED",len(moves),checks["max_error"],checks["outcomes"])

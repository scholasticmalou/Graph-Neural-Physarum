"""Rebuild synthetic endpoints, conditional contrasts and gate traces from sealed P2 archives."""
from collections import defaultdict
from pathlib import Path
import json
import sys
import numpy as np

import p2_results as p2
from p2_results import ROOT,DEST,TEST,STATIC,EVENTS,TOL,row,extract,key_for,read,sha,table,pct,med

PREV=Path(sys.argv[3]).resolve()
OLD=("joint","contrast","damage","damage_cond")
NEW=("gated","damage_gated")
CTRL=dict(zip(NEW,("contrast","damage_cond"),strict=True))
ALL=(*OLD,*NEW)
CMP=(("contrast","gated"),("joint","gated"),("damage_cond","damage_gated"),
     ("damage","damage_gated"),("joint","damage_gated"),("gated","damage_gated"))
p2.DS=(*CMP,*(("unit",a) for a in NEW))


def verify():
    seal=read(ROOT/"sealed.json")
    sig=seal["lock"]["signature"]
    for name in ("p2_policy.py","p2_fit.py","synthetic.json","seal_B.json","seal_C.json","events.pt"):
        assert sha(PREV/name)==sig[name]
    assert sig["code"]==sha(ROOT/"p2_gate_fit.py")
    assert sig["protocol"]==sha(ROOT/"GENFP_MICRO_GATE_2026-12-15.md")
    assert sha(ROOT/"sealed.json")==read(ROOT/"synthetic.json")["signature"]["seal"]
    for i,dev in enumerate(("cpu","cuda")):
        assert sha(ROOT/f"gate_{dev}.json")==seal["lock"]["gates"][i]
    stats={}
    rows=[]
    for label,rec in seal["runs"].items():
        arm,s=rec["arm"],rec["seed"]
        d=ROOT/label
        old=PREV/f"{CTRL[arm]}{s}"
        assert sha(old/"e24.pt")==read(old/"done.json")["weights"]
        assert rec["shared"]==read(old/"done.json")["shared_start"]
        assert rec==read(d/"done.json")
        assert rec["weights"]==sha(d/"e24.pt") and rec["history"]==sha(d/"history.json")
        trace=read(d/"history.json")
        prior=read(old/"history.json")
        assert len(trace)==192 and sum(v["solves"]["systems"] for v in trace)==24576
        assert trace[0]["loss"]==prior[0]["loss"] and trace[0]["delta_grad"]>0 and trace[0]["gate_grad"]==0
        for t,r in zip(trace,prior,strict=True):
            assert all(t[k]==r[k] for k in ("step","lr","event","ids","damaged"))
            assert t["grad"]>=0 and np.isfinite([t["grad"],t["loss"]]).all()
            if t["diag"]:
                for part,v in t["diag"].items():
                    rows.append(dict(arm=arm,seed=s,epoch=1+t["step"]//8,batch=t["step"],part=part,**v))
        stats[label]=dict(sha=rec["weights"],seconds=rec["seconds"],solves=rec["solves"],
              nonzero=sum(t["gate_grad"]>0 for t in trace),delta0=trace[0]["delta_grad"],
              gate2=trace[1]["gate_grad"],delta=trace[-1]["v"],k=trace[-1]["k"],bias=trace[-1]["bias"])
    table("grad.csv",rows)
    diag={}
    for arm in NEW:
        for epoch in (1,2,12,24):
            for part in ("eff","gap"):
                block=[v for v in rows if (v["arm"],v["epoch"],v["part"])==(arm,epoch,part)]
                assert len(block)==16
                scale=np.linalg.norm([v["side"] for v in block])
                diag[f"{arm}/{epoch}/{part}"]=dict(
                    cos=med([v["cos"] for v in block]),rms=float(scale/4),
                    **{k:float(np.linalg.norm([v[k] for v in block])/scale) if scale else None
                       for k in ("common","odd","delta","gate")})
    return dict(stats=stats,diag=diag)


def pair(z,key,rr):
    d,n=rr["D"],rr["N"]
    j=key["index"]
    u,v=[z[k+"_x"][1,j]-z[k+"_x"][0,j] for k in ("D","N")]
    denom=np.linalg.norm(u)*np.linalg.norm(v)
    cos=float(u@v/denom) if denom>0 else None
    pd,pn=z["D_cross_power"][j],z["N_cross_power"][j]
    prod=min(d["p1"]*pd,n["p1"]*pn)/d["p0"]**2
    assert prod>=1.-1.e-8
    return dict(**key,own1=int(d["win1"] and n["win1"]),both1=int(d["t1"] and n["t1"]),
        own15=int(d["win"] and n["win"]),both15=int(d["ok"] and n["ok"]),
        bothheld=int(d["held"] and n["held"]),reverse=int(cos is not None and cos<0),cos=cos,
        tv=.5*abs(u-v).sum(),anchor_tv=z["N_anchor_tv"][j],p0=d["p0"],D_D=d["p1"],N_N=n["p1"],
        D_N=pd,N_D=pn,gap_D_N=z["D_cross_gap"][j],gap_N_D=z["N_cross_gap"][j],
        matched=int(d["p1"]<pn and n["p1"]<pd),product_min=prod)


def traces(z,side,key):
    j=key["index"]
    def arr(k):
        return z[side+"_"+k]
    valid=arr("valid")[j]
    def active(k):
        return arr(k)[:,j][:,valid]
    tgt=arr("tgt")[j,valid]
    qmin=arr("qmin")[j,valid]
    m=(abs(active("Q")[:-1])-qmin)/np.maximum(qmin,.1)
    g=active("gate")
    w=active("shared")
    v=active("raw")
    x=active("x")
    p=arr("power")[:,j]
    gap=active("cap_deficit").max(1)
    ok=gap<=TOL
    first=int(ok.argmax()) if ok.any() else 16
    score=3*np.tanh(w+g*v)
    off=3*np.tanh(w)
    mean=3*np.tanh(w+g.mean(1,keepdims=True)*v)
    shift=score-off
    spatial=score-mean
    for t in range(15):
        near=tgt&(m[t]<=.02)
        spare=tgt&(m[t]>=.10)
        low=m[t,tgt].min()
        acute=key["split"] in EVENTS and t<first
        avg=g[t].mean()
        def group(a,mask):
            return float(a[mask].mean()) if mask.any() else None
        rec=dict(**key,side=side,t=t,beta=arr("beta")[t,j],min_margin=low,ok=int(ok[t]),
                 early=int(t<3 and low>=.10),late=int(t>=8 and ok[t] and low<=.02),acute=int(acute),
                 fresh=int(t>0 and t==first),relapse=int(t>first and not ok[t]),
                 n=valid.sum(),g=avg,gstd=g[t].std(),gmin=g[t].min(),gmax=g[t].max(),
                 raw=abs(v[t]).mean(),effective=abs(v[t]*g[t]).mean(),
                 conditional=shift[t].std(),spatial=spatial[t].std(),
                 n_near=near.sum(),n_spare=spare.sum(),g_near=group(g[t],near),g_spare=group(g[t],spare),
                 gap_shift_near=group(g[t]-g[0],near),gap_shift_spare=group(g[t]-g[0],spare),
                 amp_near=group(abs(shift[t]),near),amp_spare=group(abs(shift[t]),spare),
                 score_near=group(shift[t]-shift[t].mean(),near),
                 score_spare=group(shift[t]-shift[t].mean(),spare),
                 p0=p[0],power=p[t],gap=gap[t],next_power=p[t+1],next_gap=gap[t+1],
                 next_move=.5*abs(x[t+1]-x[t]).sum())
        for label in ("off","mean"):
            for col in ("power","gap","cos","tv","move"):
                field=label+"_"+col
                rec[field]=arr(field)[t,j]
        yield rec


def collect():
    synth=read(ROOT/"synthetic.json")
    prev=read(PREV/"synthetic.json")
    assert sha(PREV/"synthetic.json")==synth["signature"]["previous"]
    assert sha(ROOT/"p2_gate_eval.py")==synth["signature"]["code"]
    assert sha(PREV/"unit.json")==prev["unit"]
    scores,steps,pairs,probe,times=[],[],[],[],[]
    panels=("val_20",*STATIC,*EVENTS)
    for split in panels:
        for arm in ALL:
            manifest,root=(synth,ROOT) if arm in NEW else (prev,PREV)
            for s in (0,1):
                name=f"{split}_{arm}{s}.npz"
                path=root/"scores"/name
                assert sha(path)==manifest["files"][name]
                with np.load(path) as f:
                    z=dict(f)
                info=json.loads(str(z["meta"]))
                assert (info["split"],info["label"],info["seed"])==(split,arm,s)
                assert info["signature"]==manifest["signature"]
                assert info["keys"]==prev["setup"][split]["keys"]==synth["setup"][split]["keys"]
                assert info["state"]==read(root/f"{arm}{s}"/"done.json")["state"]
                sides=("D",) if split in EVENTS else ("D","N","M")
                if arm in NEW:
                    for side in sides:
                        r=info[side]
                        a=r["audit"]
                        times.append(dict(arm=arm,seed=s,split=split,side=side,n=len(info["keys"]),
                            seconds=r["seconds"],systems=r["calls"]["systems"],
                            cross=info.get("cross",{}).get("systems",0) if side=="D" else 0,
                            audit=a["calls"]["systems"],audit_seconds=a["seconds"],replay=a["check"]))
                for j,k in enumerate(info["keys"]):
                    key=dict(split=split,arm=arm,seed=s,index=j,graph=k)
                    rr={}
                    for side in sides:
                        stats=row(key_for(split,side,arm,s,j,k),extract(z,side,j),steps)
                        rr[side]=stats
                        scores.append(stats)
                        if arm in NEW:
                            probe.extend(traces(z,side,key))
                    if "N" in sides:
                        pairs.append(pair(z,key,rr))
    for split,block in read(PREV/"unit.json").items():
        keys=synth["setup"][split]["keys"]
        for side,t in block.items():
            for j,r in enumerate(t["rows"]):
                scores.append(row(key_for(split,side,"unit",-1,j,keys[j]),r,steps))
    assert len(pairs)==84*12 and len(steps)==len(scores)*16 and len(scores)==331*13
    assert len(probe)==15*331*4 and sum(r["audit"] for r in times)==len(probe)*2
    assert sum(r["systems"] for r in times)==16*331*4
    for name,block in (("paths",scores),("steps",steps),("pairs",pairs),("times",times),("traces",probe)):
        table(name+".csv",block)
    return scores,steps,pairs,probe,times


def clustered(keys,values,log=False):
    if not keys:
        return None
    x=np.asarray(values,dtype=float)
    unique,inv=np.unique(keys,return_inverse=True)
    n=len(unique)
    sums=np.bincount(inv,weights=x)
    totals=np.bincount(inv)
    weight=np.random.default_rng(1214).multinomial(n,np.full(n,1/n),size=5000)
    agg=(weight@sums)/(weight@totals)
    change=np.expm1 if log else lambda a:a
    return dict(graphs=n,n=len(keys),value=float(100*change(x.mean())),
                ci=(100*np.quantile(change(agg),[.025,.975])).tolist())


def depth(rows):
    pools={}
    def record(a):
        return a["split"],a["index"],a["seed"]
    for name,parts,side in (("D",TEST,"D"),("N",TEST,"N"),("M",TEST,"M"),("events",EVENTS,"D")):
        pools[name]={arm:{record(r):r for r in rows if r["split"] in parts and r["side"]==side and r["arm"]==arm}
                     for arm in ALL}
    data={}
    for group,a in pools.items():
        for arms in (*CMP,ALL,("joint","contrast","gated"),("damage","damage_cond","damage_gated")):
            for target in ("ok","held"):
                for both in ([False,True] if group in ("D","N") else [False]):
                    require=("D","N") if both else (group,)
                    keys=[k for k in a[arms[0]] if all(pools[side][arm][k][target] for side in require for arm in arms)]
                    field=("both_" if both else "")+group+"/"+target+"/"+",".join(arms)
                    rec=dict(n=len(keys),graphs=len({a[arms[0]][k]["graph"] for k in keys}))
                    if keys:
                        for arm in arms:
                            b=[a[arm][k] for k in keys]
                            rec[arm]=dict(power=pct([r["power"]/r["p0"] for r in b]),
                                move=float(np.mean([r["move"] for r in b])),net=float(np.mean([r["net"] for r in b])),
                                win=sum(r["win"] for r in b),stalled=sum(r["net"]<1.e-8 for r in b))
                        if len(arms)==2:
                            x,y=arms
                            rec["delta"]=clustered([a[x][k]["graph"] for k in keys],
                              [np.log(a[y][k]["power"]/a[x][k]["power"]) for k in keys],True)
                    data[field]=rec
    return data


def one_state(r):
    def distribution(a):
        return dict(n=len(a),mean=float(np.mean(a)),q=np.quantile(a,[.1,.5,.9]).tolist()) if a else None
    def arr(col):
        return [v[col] for v in r]
    def passed(prefix):
        return np.array(arr(prefix+"_gap"))<=TOL
    graphs=arr("graph")
    native=passed("next")
    costs=np.array(arr("next_power"))
    out=dict(n=len(r),graphs=len(set(graphs)),served=int(native.sum()))
    for k in ("g","gstd","raw","effective","conditional","spatial","next_move","min_margin"):
        out[k]=distribution(arr(k))
    out.update(gmin=float(min(arr("gmin"))),gmax=float(max(arr("gmax"))))
    for tag in ("mean","off"):
        flag=passed(tag)
        common=native&flag
        log=np.log(costs/np.array(arr(tag+"_power")))
        out[tag]=dict(served=int(flag.sum()),native_only=int((native&~flag).sum()),
                    alt_only=int((flag&~native).sum()),both=int(common.sum()),
                    service=clustered(graphs,native.astype(int)-flag.astype(int)),
                    power=clustered(np.array(graphs)[common].tolist(),log[common],True),
                    tv=distribution(arr(tag+"_tv")),move=distribution(arr(tag+"_move")),
                    cos=distribution(arr(tag+"_cos")))
    paired=[v for v in r if v["n_near"] and v["n_spare"]]
    out["matched"]=dict(n=len(paired),graphs=len({v["graph"] for v in paired}))
    if paired:
        for k in ("g","gap_shift","amp","score"):
            left=np.array([v[k+"_near"] for v in paired])
            right=np.array([v[k+"_spare"] for v in paired])
            out["matched"][k]=dict(near=float(left.mean()),spare=float(right.mean()),
                 less=int((left<right).sum()),diff=clustered([v["graph"] for v in paired],left-right))
    return out


def mechanism(traces):
    data={}
    for arm in NEW:
        all_rows=[v for v in traces if v["arm"]==arm and v["split"] in (*TEST,*EVENTS)]
        dn=[v for v in all_rows if v["split"] in TEST and v["side"]!="M"]
        events=[v for v in all_rows if v["split"] in EVENTS]
        stages=dict(early=[v for v in dn if v["early"]],late=[v for v in dn if v["late"]],
                    acute=[v for v in events if v["acute"]],fresh=[v for v in events if v["fresh"]],
                    relapse=[v for v in events if v["relapse"]],first=[v for v in dn if v["t"]==0])
        for stage,mask in stages.items():
            for k in ("all",0,1,"D","N"):
                subset=[v for v in mask if k=="all" or v["seed"]==k or v["side"]==k]
                if subset:
                    data[f"{arm}/{stage}/{k}"]=one_state(subset)
            if stage=="late":
                # Paired time contrast on the exact same trajectories rather than changing cohorts.
                pool={(v["graph"],v["side"],v["seed"]):v for v in stages["first"]}
                diffs=defaultdict(list)
                for v in mask:
                    key=(v["graph"],v["side"],v["seed"])
                    diffs[key].append(v["g"]-pool[key]["g"])
                if diffs:
                    data[f"{arm}/late_vs_initial"]=clustered([k[0] for k in diffs],
                                                              [np.mean(a) for a in diffs.values()])
        for tag,block in (("D",[v for v in dn if v["side"]=="D"]),("N",[v for v in dn if v["side"]=="N"]),
                          ("events",events),("M",[v for v in all_rows if v["side"]=="M"])):
            for group,subset in (("all",block),("ok",[v for v in block if v["ok"]]),
                       ("bad",[v for v in block if not v["ok"]]),
                       ("lost",[v for v in block if v["ok"] and v["next_gap"]>TOL])):
                if subset:
                    data[f"{arm}/{tag}/{group}"]=one_state(subset)
        for tag in ("next","mean","off"):
            group=defaultdict(list)
            for v in stages["first"]:
                group[v["graph"],v["seed"]].append(v[tag+"_gap"]<=TOL and v[tag+"_power"]<v["p0"]*(1-1.e-8))
            assert len(group)==80 and all(len(v)==2 for v in group.values())
            data[f"{arm}/first_pair/{tag}"]=sum(all(v) for v in group.values())
    return data


def curves(steps):
    stats=[]
    for arm in ALL:
        pool=[v for v in steps if v["arm"]==arm and v["split"] in (*TEST,*EVENTS)]
        p0={(v["split"],v["index"],v["side"],v["seed"]):v["power"] for v in pool if not v["t"]}
        reached=set()
        broken=set()
        for t in range(16):
            group=defaultdict(dict)
            events={}
            for v in pool:
                if v["t"]!=t:
                    continue
                side=v["side"]
                key=(v["split"],v["index"],v["seed"])
                if v["split"] in EVENTS:
                    events[key]=v["ok"]
                    if v["ok"]:
                        reached.add(key)
                    elif key in reached:
                        broken.add(key)
                else:
                    cost=p0[v["split"],v["index"],side,v["seed"]]
                    group[key][side]=(v["ok"],v["power"]/cost<1-1.e-8)
            assert len(group)==80 and len(events)==158
            ok=lambda v:v["D"][0] and v["N"][0]
            win=lambda v:all(v["D"]+v["N"])
            stats.append(dict(arm=arm,t=t,both=sum(int(ok(v)) for v in group.values()),
                   own=sum(int(win(v)) for v in group.values()),
                   **{side:sum(int(v[side][0]) for v in group.values()) for side in ("D","N","M")},
                   event=sum(events.values()),ever=len(reached),held=len(reached-broken)))
    table("curves.csv",stats)


if __name__=="__main__":
    training=verify()
    rows,steps,pairs,probe,times=collect()
    scores,paired=p2.panels(rows,pairs)
    curves(steps)
    metrics=mechanism(probe)
    result=dict(inputs=sha(ROOT/"synthetic.json"),source=sha(Path(__file__)),prior_source=sha(Path(p2.__file__)),
                training=training,scores=scores,paired=paired,depth=depth(rows),mechanism=metrics,
                costs={k:sum(v[k] for v in times) for k in ("n","systems","cross","audit","seconds","audit_seconds")},
                max_replay=max(v["replay"] for v in times),files={r.name:sha(r) for r in DEST.glob("*.csv")})
    with (DEST/"results.json").open("x",encoding="utf8") as f:
        json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=1)
    for arm in ALL:
        print(arm,*[scores[f"main/pair/{arm}/all"][k] for k in ("own1","own15","both15")],
              *[scores[f"events/D/{arm}/all"][k] for k in ("ok","held")],
              *[scores[f"main/M/{arm}/all"][k] for k in ("ok","win")])
    print("audit",result["costs"])

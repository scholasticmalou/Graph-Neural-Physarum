"""X4 reporting: same-machine comparisons, old archived numbers, and delivery histories."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from p2_results import (ROOT,DEST,sha,read,table,row,extract,aggregate,compare,pct)
from p2_x2_stats import cast
from p2_suffix import X3, TEST, EVENTS, INTACT, SIGN, rows, lock

BASE=("r","rq","sq0","hl","sql")


def history():
    cols=[]
    runs=read(ROOT/"sealed.json")["runs"]
    for key,meta in runs.items():
        folder=ROOT/key
        assert sha(folder/"e24.pt")==meta["weight"] and sha(folder/"history.json")==meta["history"]
        seed,a=meta["seed"],meta["arm"]
        old=read(X3/f"{a}{seed}/history.json")
        h=read(folder/"history.json")
        assert len(h)==len(old)==192 and sum(v["damaged"] for v in h)==768
        assert all(v["systems"]==128 for v in h)
        for r,s in zip(h,old,strict=True):
            assert all(r[k]==s[k] for k in ("step","ids","event","lr","damaged"))
        change=next((i for i,(x,y) in enumerate(zip(h,old)) if abs(x["loss"]-y["loss"])>1.e-5),-1)
        first=next((i for i,v in enumerate(h) if any(v["ids"][j]==0 for j,_ in v["event"])),-1)
        cols.append(dict(stage=meta["stage"],arm=a,seed=seed,source=meta["initial"],final=meta["weight"],
            clip=meta["clip"],max_grad=max(v["grad"] for v in h),first_change=change,first_graph0=first,
            observations=meta["solves"],seconds=meta["seconds"],peak=meta["peak"]))
    return cols


def collect():
    lock()
    ref=read(ROOT/"finished.json")
    manifest=read(ROOT/"sealed.json")
    assert ref["lock"]["seal"]==sha(ROOT/"sealed.json")
    assert ref["lock"]["runner"]==sha(Path(__file__).with_name("p2_factors_eval.py"))
    assert manifest["proof"]==sha(ROOT/"admission.json")
    assert sha(ROOT/"readout.csv")==ref["readout"]
    prior=read(X3/"analysis/summary.json")
    def original(name):
        path=X3/"analysis"/(name+".csv")
        assert sha(path)==prior["files"][path.name]
        return [cast(v) for v in rows(path) if v["arm"] in BASE]
    paths,pairs,steps=map(original,("paths","pairs","steps"))
    times=[]
    actions=[]
    for fn,h in ref["files"].items():
        src=ROOT/"runs"/fn
        assert sha(src)==h
        with np.load(src) as raw:
            info=json.loads(str(raw["meta"]))
            assert info["lock"]==ref["lock"]
            data={k:raw[k] for k in raw.files if k!="meta"}
        split,seed,mode,a,keys=[info[k] for k in ("split","seed","stage","arm","keys")]
        label=mode+"_"+a
        assert keys==read(X3/"finished.json")["setup"][split]["keys"]
        sides=("D",) if split in EVENTS else ("D","N","M")
        for b in sides:
            stat=info[b]
            assert stat["systems"]["all_systems"]==stat["systems"]["equilibria"]==len(keys)*16
            assert stat["memory"]==15
            times.append(dict(part=split,label=label,side=b,seed=seed,n=len(keys),seconds=stat["seconds"],**stat["systems"]))
            get=lambda k:data[b+"_"+k]
            cur=get("x")
            theta=get("theta")
            s,f=get("source"),get("full")
            mass=.5*abs(s-f).sum(-1)
            np.testing.assert_allclose(.5*abs(cur[1:]-s).sum(-1),theta*mass,atol=3.e-12,rtol=0)
            np.testing.assert_allclose(.5*abs(cur[1:]-f).sum(-1),(1.-theta)*mass,atol=3.e-12,rtol=0)
            assert (theta>=0.).all() and (theta<=1.).all()
            assert not get("features")[0,...,1].any()
            np.testing.assert_allclose(get("features")[1:,...,1],np.diff(get("features")[...,0],axis=0),
                                       atol=1.e-12,rtol=0.)
            ok=get("cap_deficit").max(-1)<=1.e-6
            first=np.where(ok.any(0),ok.argmax(0),16)
            for j,key in enumerate(keys):
                for t in range(15):
                    if split in EVENTS:
                        phase="before" if t<first[j] else "fresh" if t==first[j] else "safe" if ok[t,j] else "relapse"
                    else:
                        phase="first" if t==0 else "loose" if get("m0")[t,j]>=.1 else "near" if ok[t,j] else "low"
                    actions.append(dict(label=label,seed=seed,part=split,side=b,index=j,graph=key,t=t,phase=phase,
                            ok=int(ok[t,j]),nxt=int(ok[t+1,j]),dose=theta[t,j],B=mass[t,j],
                            gain=get("gain")[t,j],room=get("room")[t,j],dist=get("dist")[t,j],
                            move=.5*abs(cur[t+1,j]-cur[t,j]).sum()))
        for j,key in enumerate(keys):
            tag=dict(policy="damage_gated",arm=label,seed=seed,split=split,index=j,graph=key)
            block={b:row(dict(**tag,side=b),extract(data,b,j),steps) for b in sides}
            paths.extend(block.values())
            if len(sides)>1:
                d,n=block["D"],block["N"]
                x,y=[data[b+"_x"][1,j]-data[b+"_x"][0,j] for b in ("D","N")]
                pairs.append(dict(**tag,reverse=int(x@y<0),own1=d["win1"]*n["win1"],own15=d["win"]*n["win"],
                        both1=d["t1"]*n["t1"],both15=d["ok"]*n["ok"],bothheld=d["held"]*n["held"],p0=d["p0"]))
    return paths,pairs,steps,times,actions


def hold(r):
    return r["states"].rfind("0")+1


def aggregate_rows(block,paired):
    if paired:
        row0={k:sum(v[k] for v in block) for k in ("own1","own15","both1","both15","bothheld","reverse")}
        row0["n"]=len(block)
    else:
        row0=aggregate(block)
        row0.update(last_first=sum(v["first"]==15 for v in block),
                    late=sum(v["first"]>10 for v in block),
                    relapsed=row0["ever"]-row0["held"],never=len(block)-row0["ever"],
                    stay=float(np.mean([hold(r) for r in block])),
                    first_capped=float(np.mean([v["first"] if v["first"]>=0 else 16 for v in block])))
    if len({r["seed"] for r in block})==2:
        for k in (("own1","own15") if paired else ("ok","held")):
            left,right=[{(r["split"],r["index"]) for r in block if r[k] and r["seed"]==i} for i in (0,1)]
            row0["stable_"+k]=len(left&right)
    return row0


def signal(rows0):
    cells=defaultdict(list)
    for v in rows0:
        z="event" if v["part"] in EVENTS else v["side"]
        if v["part"]=="equal_pressure_24":
            continue
        for seed in (v["seed"],"all"):
            for name in ("all",v["phase"]):
                cells[v["label"],seed,z,name].append(v)
    return [dict(label=a,seed=s,side=b,state=q,n=len(items),loss=sum(v["ok"] and not v["nxt"] for v in items),
                 **{k:np.mean([v[k] for v in items]) for k in ("dose","B","gain","dist","room","move")})
            for (a,s,b,q),items in cells.items()]


def readouts(labels):
    raw=list(rows(ROOT/"readout.csv"))
    blocks=defaultdict(list)
    for r in raw:
        risk=(r["ok"]==r["good_s"]=="1" and r["good_f"]=="0")
        safe=(r["ok"]==r["good_s"]==r["good_f"]=="1")
        pane="event" if r["split"] in EVENTS else r["side"]
        for k in ("all","risk" if risk else "safe" if safe else "other"):
            for seed in (int(r["seed"]),"all"):
                blocks[pane,k,seed].append(r)
    records=[]
    for (b,cohort,s),rr in blocks.items():
        for label in labels:
            get=lambda part:np.array([float(t[label+part]) for t in rr])
            effect=get("_trend")
            v=get("")
            records.append(dict(label=label,side=b,group=cohort,seed=s,n=len(rr),
              mean=v.mean(),median=np.median(v),below=int((v<.5).sum()),trend_abs=abs(effect).mean(),
              trend=effect.mean(),less=int((effect< -1.e-12).sum()),material_less=int((effect<-.01).sum()),
              more=int((effect>1.e-12).sum()),input_abs=abs(get("_input")).mean(),
              input_effect=get("_input").mean()))
    return records


def key(v):
    return v["split"],v["seed"],v["index"]


def paired_changes(x,y):
    aa={key(v):v for v in x}
    bb={key(v):v for v in y}
    assert aa.keys()==bb.keys()
    out={}
    for flag in ("ok","held","ever"):
        out[flag]=dict(gain=sum(not a[flag] and bb[k][flag] for k,a in aa.items()),
                       loss=sum(a[flag] and not bb[k][flag] for k,a in aa.items()))
    for t in (5,10):
        rr=[(a["states"][t:],bb[k]["states"][t:]) for k,a in aa.items()
            if a["states"][t]==bb[k]["states"][t]=="1"]
        out[str(t)]=dict(n=len(rr),left=sum("0" not in a for a,b in rr),right=sum("0" not in b for a,b in rr))
    return out


def joint(power,base,action):
    indexed={k:{key(v):v for v in power["D"][k]} for k in (base,action)}
    graphs=sorted({v["graph"] for v in indexed[base].values()})
    assert len(graphs)==40
    W=np.random.default_rng(1214).multinomial(40,[1/40]*40,size=5000)
    weights=np.vstack((np.ones(40),W))
    out={}
    means=[]
    for side in ("D","N","event"):
        m=np.zeros((40,2))
        lhs={key(v):v for v in power[side][base]}
        for v in power[side][action]:
            z=lhs[key(v)]
            assert z["graph"]==v["graph"] and abs(z["p0"]-v["p0"])<1.e-6
            if v["ok"] and z["ok"]:
                m[graphs.index(v["graph"])]+=(np.log(v["power"]/z["power"]),1)
        r=weights@m
        assert r[0,1]>0
        x=np.divide(r[:,0],r[:,1],out=np.full(len(r),np.nan),where=r[:,1]>0)
        out[side]=dict(n=int(r[0,1]),mean=100*np.expm1(x[0]),
                       ci=(100*np.expm1(np.nanquantile(x[1:],[.025,.975]))).tolist())
        means.append(x)
    z=100*np.expm1(np.mean(means,axis=0))
    out.update(mean=z[0],ci=np.nanquantile(z[1:],[.025,.975]).tolist())
    return out


def report():
    history_rows=history()
    paths,pairs,steps,times,actions=collect()
    new=sorted({x["label"] for x in times})
    labels=[*BASE,*new]
    assert len(paths)==len(labels)*542 and len(pairs)==len(labels)*128
    cells={}
    public=[]
    scores={}
    for name,parts in (("main",TEST),("event",EVENTS),*((k,(k,)) for k in (*INTACT,*EVENTS))):
        for side in ("D","N","M","pair"):
            sample=[r for r in (pairs if side=="pair" else paths) if r["split"] in parts and
                    (side=="pair" or r["side"]==side)]
            if not sample:
                continue
            if name in ("main","event"):
                cells[side if name=="main" else name]={}
            for label0 in labels:
                full=[v for v in sample if v["arm"]==label0]
                if name in ("main","event"):
                    cells[side if name=="main" else name][label0]=full
                for seed in ("all",0,1):
                    rr=[v for v in full if seed=="all" or seed==v["seed"]]
                    values=aggregate_rows(rr,side=="pair")
                    scores[f"{name}/{side}/{label0}/{seed}"]=values
                    public.append(dict(group=name,side=side,label=label0,seed=seed,**values))
    contrasts=[]
    for a,old in (("h","hl"),("sq","sql")):
        ctrl="o_"+a if "o_"+a in new else old
        contrasts += [(old,"hist_"+a),(ctrl,"p_"+a),(old,"p_"+a)]
        if "o_"+a in new:
            contrasts.append(("hist_"+a,ctrl))
        if "t_"+a in new:
            contrasts += [(ctrl,"t_"+a),("p_"+a,"pt_"+a),("t_"+a,"pt_"+a)]
    contrasts += [("p_h","p_sq"),*(("rq",v) for v in new)]
    paired,service,energy={},{},{}
    for a,b in contrasts:
        tag=a+":"+b
        paired[tag]={k:compare(v[a],v[b],k=="pair") for k,v in cells.items()}
        service[tag]=paired_changes(cells["event"][a],cells["event"][b])
        energy[tag]=joint(cells,a,b)
    gates={}
    for l in labels:
        pair=scores[f"main/pair/{l}/all"]
        occ=scores[f"event/D/{l}/all"]
        mid=scores[f"main/M/{l}/all"]
        print(l,*(pair[k] for k in ("own1","own15","stable_own15")),
              *(occ[k] for k in ("ever","ok","held")),mid["ok"],mid["win"],round(mid["ok_power"],3))
        if l in new:
            pw=energy["rq:"+l]
            test=dict(t1=pair["own1"]>=75,t15=pair["own15"]>=75,
                      stable=min(scores[f"main/pair/{l}/{s}"]["own15"] for s in (0,1))>=36
                             and pair["stable_own15"]>=35,
                      recovery=occ["ok"]>=108,held=occ["held"]>=68,
                      power=pw["mean"]<=-2 and pw["ci"][1]<0)
            gates[l]=dict(**test,passed=all(test.values()))
    fields=dict.fromkeys(k for v in public for k in v)
    all_tables={"paths":paths,"pairs":pairs,"steps":steps,"time":times,"train":history_rows,
         "scores":[{k:r.get(k) for k in fields} for r in public],"actions":actions,
         "phase":signal(actions),"trend":readouts(new)}
    for k,v in all_tables.items():
        table(k+".csv",v)
    out=dict(sources=sha(ROOT/"finished.json"),code=sha(Path(__file__)),scores=scores,gates=gates,
             paired=paired,windows=service,energy=energy,files={p.name:sha(p) for p in DEST.glob("*.csv")})
    with (DEST/"report.json").open("x",encoding="utf8") as fp:
        json.dump(out,fp,indent=1,allow_nan=False)


if __name__=="__main__":
    report()

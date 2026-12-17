"""P2-X2 frozen closed-loop summaries and paired comparisons. Synthetic arrays only."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from collections import defaultdict
from p2_results import (ROOT,DEST,sha,read,table,row,extract,compare,aggregate,
                        TOL,TEST,STATIC,EVENTS,pct,med)

PREV=Path(sys.argv[3]).resolve()
NEW=("rq","ha","ra","aq","soft")
OLD=("f","s","h","r","a")
POLS=("damage_gated","gated")
PAIRS=(("r","rq"),("h","ha"),("r","ra"),("ha","ra"),("rq","aq"),("ra","aq"),("ha","aq"),
       ("aq","soft"),("r","aq"),("r","ha"),("r","soft"),("f","aq"),("s","aq"),("a","aq"),
       ("ha","soft"),("r","f"))
TARGET="54db40594bccff012dc0b4426cf52aec1da448ab8cc12530cf387ab46e8a4e2e"
PREFIX="GENFP_MICRO_X2_2026-12-15"


def read_rows(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def cast(z):
    strings=("policy","graph","arm","states","split","side")
    reals=("p0","p1","power","gap","gap0","area","move","net","obj","best_power","best_obj","objective")
    return {k:(v if k in strings else None if v=="" else float(v) if k in reals else int(v)) for k,v in z.items()}


def manifest():
    assert sha(ROOT/"finished.json")==TARGET
    src=read(ROOT/"finished.json")
    lock=src["lock"]
    stamp=lock["signature"]
    for dev in ("cpu","cuda"):
        assert sha(ROOT/("gate_"+dev+".json"))==stamp[dev]
    sig=stamp["sig"]
    assert sha(ROOT/"p2_x2.py")==sig["program"] and sha(ROOT/"p2_x2_gate.py")==sig["checks"]
    assert sha(ROOT/(PREFIX+".md"))==sig["protocol"] and sha(ROOT/"p2_x2_run.py")==lock["runner"]
    assert sig["old"]==sha(PREV/"finished.json")
    assert len(src["files"])==20
    return src,read(PREV/"finished.json")


def paired_delta(lhs,rhs,flag):
    x={k for k,r in lhs.items() if r[flag]}
    y={k for k,r in rhs.items() if r[flag]}
    return dict(common=len(x&y),gained=len(y-x),lost=len(x-y))


def byrow(r):
    return r["split"],r["index"],r["seed"]


def contrasts(pool,paired):
    groups=defaultdict(list)
    for v in pool:
        groups[v["arm"]].append(v)
    results={}
    for left,right in PAIRS:
        a,b=groups[left],groups[right]
        rec=compare(a,b,paired)
        A={byrow(v):v for v in a}
        B={byrow(v):v for v in b}
        for flag in (("own15","bothheld") if paired else ("held","ok")):
            common=paired_delta(A,B,flag)
            if not paired:
                clean=[k for k in A if A[k][flag] and B[k][flag]]
                common["left"]=pct([A[k]["power"]/A[k]["p0"] for k in clean])
                common["right"]=pct([B[k]["power"]/B[k]["p0"] for k in clean])
                common["relative"]=pct([B[k]["power"]/A[k]["power"] for k in clean])
            rec[flag+"_pairs"]=common
        results[left+":"+right]=rec
    return results


def dose_rows(z,side,keys,policy,arm,split,seed):
    x=z[side+"_x"]
    ok=z[side+"_cap_deficit"].max(2)<=TOL
    t0=np.where(ok.any(0),ok.argmax(0),16)
    get=lambda k:z[side+"_"+k]
    s,f=get("source"),get("full")
    b=.5*abs(s-f).sum(2)
    kappa=get("theta")
    jmean=(s+(f-s)*kappa[...,None])
    gap=.5*abs(x[1:]-jmean).sum(2)
    room=2*kappa*(1-kappa)*b
    np.testing.assert_allclose(b,get("B"),rtol=0,atol=1.e-13)
    np.testing.assert_allclose(room,get("room"),rtol=0,atol=1.e-13)
    np.testing.assert_allclose(gap,get("dist"),rtol=0,atol=1.e-13)
    assert (gap-room).max()<=3.e-12
    assert (abs(.5*abs(x[1:]-s).sum(2)-b*kappa)<3.e-12).all()
    assert (abs(.5*abs(x[1:]-f).sum(2)-b*(1.-kappa))<3.e-12).all()
    assert not ((get("beta")[:-1]==0)&(b>1.e-12)).any()
    if arm!="rq":
        c=(.02-np.minimum(get("m0"),get("mf")))/.02
        v=(get("mf")-get("ms"))/.02
        sigmoid=lambda a:np.exp(-np.logaddexp(-a,0.))
        np.testing.assert_allclose(kappa,sigmoid(-c)+sigmoid(c)*sigmoid(v),rtol=0,atol=1.e-14)
    members=get("members").sum(-1)
    assert (get("neff")<=members+1.e-9).all()
    assert not (get("members")&~get("tgt")).any()
    if arm not in ("ha","ra"):
        w=get("weight")
        np.testing.assert_allclose(w.sum(-1),1.,rtol=0,atol=1.e-12)
        np.testing.assert_allclose(1./np.sum(w*w,-1),get("neff"),atol=1.e-9,rtol=0)
        assert not (w[~get("members")]>0).any()
    for t in range(15):
        for j,k in enumerate(keys):
            event=split in EVENTS
            stage=("acute" if t<t0[j] else "fresh" if t==t0[j] else "relapse" if not ok[t,j] else "later") if event else "intact"
            yield dict(policy=policy,arm=arm,split=split,seed=seed,index=j,graph=k,side=side,
                t=t,ok=int(ok[t,j]),next_ok=int(ok[t+1,j]),stage=stage,theta=kappa[t,j],
                rho=get("rho")[t,j],m0=get("m0")[t,j],ms=get("ms")[t,j],mf=get("mf")[t,j],
                beta=get("beta")[t,j],B=b[t,j],room=room[t,j],dist=gap[t,j],
                used=gap[t,j]/room[t,j] if room[t,j]>1.e-12 else None,
                members=members[t,j],targets=get("tgt")[j].sum(),neff=get("neff")[t,j],
                err=get("err")[t,j],move=.5*abs(x[t+1,j]-x[t,j]).sum())


def collect():
    data,prior=manifest()
    stamp=read(PREV/"analysis"/"closed.json")
    def prev(k):
        fn=PREV/"analysis"/(k+".csv")
        assert sha(fn)==stamp["files"][fn.name]
        return [cast(r) for r in read_rows(fn)]
    paths,pairs,steps=prev("paths"),prev("pairs"),prev("steps")
    times,signals=[],[]
    for name,h in data["files"].items():
        path=ROOT/"runs"/name
        assert sha(path)==h
        with np.load(path) as z:
            meta=json.loads(str(z["meta"]))
            assert meta["x1"]==prior["files"][name] and meta["lock"]==data["lock"]
            pol,split,s=meta["policy"],meta["split"],meta["seed"]
            keys=meta["keys"]
            assert pol in POLS and keys==prior["setup"][split]["keys"]==data["setup"][split]["keys"]
            sides=("D",) if split in EVENTS else ("D","N","M")
            for side in sides:
                for method,r in meta[side].items():
                    times.append(dict(policy=pol,seed=s,split=split,side=side,op=method,
                         n=len(keys),seconds=r["seconds"],**r["systems"]))
            for a in NEW:
                pack={}
                for side in sides:
                    prefix=side+"_"+a+"_"
                    pack.update({side+"_"+k[len(prefix):]:z[k] for k in z.files if k.startswith(prefix)})
                    signals.extend(dose_rows(pack,side,keys,pol,a,split,s))
                for j,key in enumerate(keys):
                    tag=dict(policy=pol,arm=a,seed=s,split=split,index=j,graph=key)
                    rec={}
                    for side in sides:
                        rec[side]=row(dict(**tag,side=side),extract(pack,side,j),steps)
                        paths.append(rec[side])
                    if len(sides)>1:
                        d,n=rec["D"],rec["N"]
                        u,v=[pack[b+"_x"][1,j]-pack[b+"_x"][0,j] for b in ("D","N")]
                        pairs.append(dict(**tag,reverse=int(u@v<0),own1=d["win1"]*n["win1"],
                            own15=d["win"]*n["win"],both1=d["t1"]*n["t1"],both15=d["ok"]*n["ok"],
                            bothheld=d["held"]*n["held"],p0=d["p0"]))
    assert len(paths)==10840 and len(pairs)==2560 and len(steps)==len(paths)*16 and len(signals)==81300
    cost={}
    for op in (*NEW,"same","xq"):
        block=[t for t in times if t["op"]==op]
        v={k:sum(t[k] for t in block) for k in ("seconds","equilibria","adjoints","all_systems","n")}
        assert v["all_systems"]=={"same":119400,"xq":9480}.get(op,17344)
        cost[op]=v
    for name,records in (("paths",paths),("pairs",pairs),("steps",steps),("times",times),("signals",signals)):
        table(name+".csv",records)
    return paths,pairs,steps,signals,cost



def closed_summary(paths,pairs,steps):
    out={}
    paired={}
    public=[]
    for policy in POLS:
        subsets={"main":TEST,"events":EVENTS,**{v:(v,) for v in (*STATIC,*EVENTS)}}
        for label,splits in subsets.items():
            for side in ("pair","D","N","M"):
                block=[r for r in (pairs if side=="pair" else paths) if r["policy"]==policy
                    and r["split"] in splits and (side=="pair" or r["side"]==side)]
                if not block:
                    continue
                tag=f"{policy}/{label}/{side}"
                if label in ("main","events"):
                    paired[tag]=contrasts(block,side=="pair")
                for a in (*OLD,*NEW):
                    for seed in ("all",0,1):
                        b=[r for r in block if r["arm"]==a and (seed=="all" or r["seed"]==seed)]
                        if side=="pair":
                            record={k:sum(v[k] for v in b) for k in ("own1","own15","both1","both15","bothheld","reverse")}
                            record.update(n=len(b),topologies=len({r["graph"] for r in b}))
                            field="own15"
                        else:
                            record=aggregate(b)
                            field="ok"
                        if seed=="all":
                            keys=defaultdict(list)
                            for r in b:
                                keys[r["split"],r["index"]].append(r[field])
                            assert all(len(v)==2 for v in keys.values())
                            record["bothseeds"]=sum(all(v) for v in keys.values())
                        rec=dict(policy=policy,split=label,side=side,action=a,seed=seed,**record)
                        public.append(rec)
                        out[f"{tag}/{a}/{seed}"]=record
    curves=[]
    for pol in POLS:
        for a in (*OLD,*NEW):
            group=[z for z in steps if z["policy"]==pol and z["arm"]==a and z["split"] in (*TEST,*EVENTS)]
            p0={(r["split"],r["index"],r["seed"],r["side"]):r["power"] for r in group if not r["t"]}
            seen=set()
            broken=set()
            for t in range(16):
                entries=[v for v in group if v["t"]==t]
                paired_now=defaultdict(list)
                event=[]
                for r in entries:
                    key=r["split"],r["index"],r["seed"]
                    if r["split"] in EVENTS:
                        event.append(r)
                        if r["ok"]:
                            seen.add(key)
                        elif key in seen:
                            broken.add(key)
                    elif r["side"]!="M":
                        paired_now[key].append(r["ok"] and r["power"]<p0[key+(r["side"],)]*(1.-1.e-8))
                assert len(paired_now)==80 and len(event)==158
                curves.append(dict(policy=pol,action=a,t=t,dual=sum(all(v) for v in paired_now.values()),
                       recovered=sum(r["ok"] for r in event),ever=len(seen),held=len(seen-broken)))
    table("curves.csv",curves)
    keys=list(dict.fromkeys(k for v in public for k in v))
    table("scores.csv",[{k:r.get(k) for k in keys} for r in public])
    return out,paired


def doses(signals):
    groups=defaultdict(list)
    for v in signals:
        if v["split"] not in (*EVENTS,*TEST):
            continue
        side="events" if v["split"] in EVENTS else v["side"]
        phases=["all","first" if v["t"]==0 else "later_steps"]
        if side=="events":
            phases.append(v["stage"])
        if v["ok"] and v["m0"]<=.02:
            phases.append("near")
        if v["m0"]>=.10:
            phases.append("loose")
        for stage in phases:
            for s in (v["seed"],"all"):
                groups[v["policy"],v["arm"],side,stage,s].append(v)
    rows=[]
    for (pol,a,side,phase,s),block in groups.items():
        r=dict(policy=pol,arm=a,side=side,phase=phase,seed=s,n=len(block),graphs=len({v["graph"] for v in block}))
        for col in ("theta","rho","m0","ms","mf","beta","B","room","dist","used","members","targets","neff","move"):
            arr=[v[col] for v in block if v[col] is not None]
            r[col]=float(np.mean(arr)) if arr else None
        r["q10"],r["median"],r["q90"]=np.quantile([v["theta"] for v in block],[.1,.5,.9]).tolist()
        r["total_weighted"]=sum(v["theta"]*v["B"] for v in block)/sum(v["B"] for v in block) if r["B"] else None
        r["room_zero"]=sum(v["room"]<=1.e-12 for v in block)
        r["near_s"]=sum(v["theta"]<=.05 for v in block)
        r["near_f"]=sum(v["theta"]>=.95 for v in block)
        r["usable"]=sum(.05<v["theta"]<.95 for v in block)
        r["neff_15"]=sum(v["neff"]>=1.5 for v in block)
        r["beta_zero"]=sum(v["beta"]==0 for v in block)
        r["B_zero"]=sum(v["B"]<=1.e-12 for v in block)
        r["maxerr"]=max(v["err"] for v in block)
        rows.append(r)
    table("dose.csv",rows)


def retain(paths):
    records=[]
    details=[]
    for pol in POLS:
        ev=[v for v in paths if v["policy"]==pol and v["split"] in EVENTS]
        groups={a:{byrow(r):r for r in ev if r["arm"]==a} for a in (*NEW,*OLD)}
        for a,b in (("h","r"),*PAIRS):
            x,y=groups[a],groups[b]
            assert x.keys()==y.keys()
            for seed in ("all",0,1):
                cases=[k for k in x if seed=="all" or k[2]==seed]
                u={k:x[k] for k in cases}
                v={k:y[k] for k in cases}
                r=dict(policy=pol,left=a,right=b,seed=seed,n=len(cases))
                for field in ("held","ever","ok"):
                    stats=paired_delta(u,v,field)
                    r.update({field+"_"+k:t for k,t in stats.items()})
                for t in (5,10):
                    good=[k for k in cases if x[k]["states"][t]==y[k]["states"][t]=="1"]
                    r["at"+str(t)]=len(good)
                    for leg,values in (("left",x),("right",y)):
                        r[leg+str(t)]=sum("0" not in values[k]["states"][t:] for k in good)
                records.append(r)
            for k in x:
                first=next((t for t,(i,j) in enumerate(zip(x[k]["states"],y[k]["states"],strict=True)) if i!=j),-1)
                details.append(dict(policy=pol,left=a,right=b,split=k[0],index=k[1],seed=k[2],graph=x[k]["graph"],
                    first_service_diff=first,first_left=x[k]["first"],first_right=y[k]["first"],
                    held_left=x[k]["held"],held_right=y[k]["held"],left_states=x[k]["states"],
                    right_states=y[k]["states"],change=y[k]["held"]-x[k]["held"]))
    table("retain.csv",records)
    table("transitions.csv",details)


if __name__=="__main__":
    paths,pairs,steps,signals,cost=collect()
    scores,paired=closed_summary(paths,pairs,steps)
    doses(signals)
    retain(paths)
    for policy in POLS:
        for act in (*OLD,*NEW):
            S=lambda k:scores[f"{policy}/{k}/{act}/all"]
            print(policy,act,*[S("main/pair")[k] for k in ("own1","own15","bothseeds")],
                  *[S("events/D")[k] for k in ("ever","ok","held")],round(S("events/D")["area"],3),
                  S("main/M")["ok"],S("main/M")["win"],flush=True)
    result=dict(scores=scores,paired=paired,cost=cost,source=TARGET,code=sha(Path(__file__)),
          history=sha(Path(__file__).with_name("p2_results.py")),files={f.name:sha(f) for f in DEST.glob("*.csv")})
    with (DEST/"summary.json").open("x",encoding="utf8") as h:
        json.dump(result,h,allow_nan=False,indent=1)

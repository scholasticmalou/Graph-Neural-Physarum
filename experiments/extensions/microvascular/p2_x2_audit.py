"""Read-only diagnosis and export of P2-X2. No new proposals, training or physics solves."""
from collections import Counter,defaultdict
import json
import shutil
from pathlib import Path
import numpy as np
from p2_x2_stats import ROOT,PREV,DEST,POLS,NEW,OLD,TOL,EVENTS,TEST,PREFIX,sha,read,read_rows,manifest
from p2_x2_steps import uniform_table

RUN=ROOT/"analysis"
SAME=ROOT/"intervention"


def avg(x):
    return float(np.mean(x)) if len(x) else None


def med(x):
    return float(np.median(x)) if len(x) else None


def ledger():
    src,before=manifest()
    table=[]
    all_error=0.
    for name,h in src["files"].items():
        if not name.startswith("event_"):
            continue
        assert sha(ROOT/"runs"/name)==h
        assert sha(PREV/"runs"/name)==before["files"][name]
        with np.load(ROOT/"runs"/name) as z,np.load(PREV/"runs"/name) as p:
            meta=json.loads(str(z["meta"]))
            exact=lambda k:z["D_offline_"+k]
            take=lambda k:z["D_same_"+k]
            old=lambda k:p["D_same_"+k]
            s,f=old("s_x"),old("f_x")
            qs,qf=old("s_q"),old("f_q")
            m=abs(f-s)
            b=m.sum(2)*.5
            scale=z["D_qmin"].clip(min=.1)
            w,wt=take("weight"),exact("weight")
            xc,rc=exact("credit"),take("credit")
            y,t=take("rq_x"),exact("xq_x")
            np.testing.assert_allclose(xc.sum(2),(wt*(abs(qf)-abs(qs))/scale).sum(2),rtol=1.e-8,atol=1.e-8)
            np.testing.assert_allclose(wt.sum(-1),1.,atol=1.e-12)
            def ratio(q):
                return np.divide(abs(q-s),m,out=np.zeros_like(m),where=m>1.e-15)
            gain=((ratio(t)-.5)*xc).sum(2)
            realized=((ratio(y)-.5)*xc).sum(2)
            all_error=max(all_error,float((realized-gain).max()))
            assert (realized-gain).max()<1.e-9 and gain.min()>-1.e-10
            def missed(q):
                return (z["D_qmin"]-abs(q)>TOL)&z["D_ha_tgt"]
            rq_ok=~missed(take("rq_q")).any(2)
            xq_ok=~missed(exact("xq_q")).any(2)
            critical=old("a_target")
            matched=(take("members")&critical).any(2)
            cov=(wt*take("members")).sum(2)
            overlap=abs(w-wt).sum(2)*.5
            current_ok=~missed(np.concatenate((z["D_rq_Q"][:1],qf[:-1]),axis=0)).any(2)
            reached=np.maximum.accumulate(current_ok,0)
            # Distinguish new damage relative to H from an already unresolved shortage.
            hbad=missed(old("h_q"))
            transfers={}
            for tag,q in (("R",old("r_q")),("RQ",take("rq_q")),("X",old("a_q")),("XQ",exact("xq_q"))):
                lost=missed(q)
                blind=~(lost&critical).any(2)&lost.any(2)
                new=(lost&~hbad&~critical).any(2)
                transfers[tag+"_remaining"]=blind&~new
                transfers[tag+"_new"]=blind&new
            for k in range(15):
                for j,g in enumerate(meta["keys"]):
                    stage="served" if current_ok[k,j] else "relapse" if reached[k,j] else "acute"
                    v=realized[k,j]
                    g0=gain[k,j]
                    table.append(dict(policy=meta["policy"],split=meta["split"],index=j,graph=g,t=k,seed=meta["seed"],
                        phase=stage,rq=int(rq_ok[k,j]),xq=int(xq_ok[k,j]),critical=int(matched[k,j]),
                        exact_weight_covered=cov[k,j],weight_tv=overlap[k,j],opt_gain=g0,kept=v,
                        fraction=v/g0 if g0>1.e-10 else None,B=b[k,j],
                        shift=.5*abs(y[k,j]-t[k,j]).sum(),**{k2:int(v2[k,j]) for k2,v2 in transfers.items()}))
    assert len(table)==4740
    uniform_table(PREFIX+"_LEDGER",table)
    stats={}
    for pol in POLS:
        for phase in ("all","served","acute","relapse"):
            pop=[v for v in table if v["policy"]==pol and (phase=="all" or v["phase"]==phase)]
            for sel in ("all","xq_only","rq_only","both","neither"):
                batch=[v for v in pop if sel=="all" or (v["rq"],v["xq"])==
                      {"xq_only":(0,1),"rq_only":(1,0),"both":(1,1),"neither":(0,0)}.get(sel)]
                if not batch:
                    continue
                record=dict(n=len(batch),critical=sum(v["critical"] for v in batch),
                        covered=avg([v["exact_weight_covered"] for v in batch]),
                        weight_tv=avg([v["weight_tv"] for v in batch]),
                        positive=int(sum(v["kept"]>1.e-10 for v in batch)),
                        nonzero=sum(v["fraction"] is not None for v in batch),
                        fraction=med([v["fraction"] for v in batch if v["fraction"] is not None]),
                        gain_ratio=float(sum(v["kept"] for v in batch)/sum(v["opt_gain"] for v in batch)))
                for suffix in ("_new","_remaining"):
                    for code in ("R","RQ","X","XQ"):
                        record[code+suffix]=sum(v[code+suffix] for v in batch)
                stats[pol+"/"+phase+"/"+sel]=record
    return stats,all_error


def verify_steps():
    # Same graph may own several different events. Never join on just (graph, seed).
    steps=read_rows(RUN/"steps.csv")
    paths=read_rows(RUN/"paths.csv")
    keys=lambda v:(v["policy"],v["arm"],v["seed"],v["split"],v["index"],v["graph"])
    tracks=defaultdict(list)
    for r in steps:
        tracks[keys(r)+(r["side"],)].append(r)
    assert len(tracks)==len(paths)==10840 and len(steps)==173440
    eligible={}
    for v in paths:
        group=keys(v)+(v["side"],)
        r=tracks[group]
        assert [int(t["t"]) for t in r]==list(range(16))
        good="".join(str(int(float(t["gap"])<=TOL)) for t in r)
        assert good==v["states"] and int(v["held"])==int("1" in good and "10" not in good)
        assert int(v["first"])==good.find("1")
        eligible[group]=[bit=="1" and float(t["power"])<float(v["p0"])*(1.-1.e-8)
                         for bit,t in zip(good,r,strict=True)]
    pairs=read_rows(RUN/"pairs.csv")
    for p in pairs:
        key=keys(p)
        for t in (1,15):
            assert int(p["own"+str(t)])==all(eligible[key+(k,)][t] for k in ("D","N"))
    return dict(paths=len(paths),states=len(steps),pairs=len(pairs))


def assess_transitions():
    by={}
    for v in read_rows(RUN/"signals.csv"):
        if v["split"] in EVENTS:
            by[v["policy"],v["arm"],v["seed"],v["split"],v["index"],int(v["t"])]=v
    result=[]
    for pairing in read_rows(RUN/"transitions.csv"):
        if (pairing["left"],pairing["right"]) not in (("r","rq"),("rq","aq"),("ra","aq"),("aq","soft")):
            continue
        k=pairing["seed"],pairing["split"],pairing["index"]
        for which in ("left","right"):
            method=pairing[which]
            if method not in NEW:
                continue
            path=pairing[which+"_states"]
            if "10" not in path:
                continue
            at=path.index("10")
            row=by[pairing["policy"],method,*k,at]
            assert row["ok"]=="1" and row["next_ok"]=="0"
            left=path.find("1")
            u=min(float(row[x]) for x in ("m0","mf"))
            ms,mf=map(float,(row["ms"],row["mf"]))
            t=float(row["theta"])
            reason=("fixed" if method=="rq" else "wide" if u>=.02 else "F_rank"
                    if mf>=ms else "joint" if t>=.5 else "below")
            result.append(dict(**row,versus=pairing["right" if which=="left" else "left"],
                     other_held=pairing["held_right" if which=="left" else "held_left"],
                     recovery=left,lag=at+1-left,reason=reason))
    uniform_table(PREFIX+"_FIRST_LOSS",result)
    stats={}
    for pol in POLS:
        for left,right in (("r","rq"),("rq","aq"),("ra","aq"),("aq","soft")):
            cohort=[v for v in result if v["policy"]==pol and v["arm"]==right and v["versus"]==left]
            for state in ("all","other_held"):
                r=[v for v in cohort if state=="all" or v["other_held"]=="1"]
                if not r:
                    continue
                stats[f"{pol}/{left}:{right}/{state}"]=dict(n=len(r),labels=Counter(v["reason"] for v in r),
                     median_t=med([int(v["t"])+1 for v in r]),lag=med([v["lag"] for v in r]),
                     right_after=sum(v["lag"]==1 for v in r),both_predict_ok=sum(min(float(v["mf"]),float(v["ms"]))>=0 for v in r),
                     **{k:med([float(v[k]) for v in r]) for k in ("theta","m0","ms","mf","B","neff","dist","room")})
    return stats


def verify_bias():
    rqs=read_rows(SAME/"same.csv")
    result={}
    for pol in POLS:
        domain=[r for r in rqs if r["policy"]==pol and r["split"] in EVENTS]
        for k in ("all","served","acute","relapse"):
            group=[v for v in domain if k=="all" or (k=="served" and v["bad0"]=="0.0") or v["stage"]==k]
            # Paired opportunity comparison: fix original states and require S to work when F fails.
            ss=[v for v in group if float(v["s_ok"]) and not float(v["f_ok"])]
            blocks=defaultdict(list)
            for v in ss:
                ms,mf,m0,theta=[float(v[k]) for k in ("ms","mf","m0","theta")]
                tag="wide" if min(mf,m0)>=.02 else "F_rank" if mf>=ms else "joint" if theta>=.5 else "below"
                blocks[tag].append(v)
            stats={}
            for tag,items in blocks.items():
                stats[tag]=dict(n=len(items),median=med([float(w["theta"]) for w in items]),
                             rq=sum(int(float(w["rq_ok"])) for w in items),
                             aq=sum(int(float(w["aq_ok"])) for w in items))
            result[f"{pol}/{k}"]=stats
    return result


if __name__=="__main__":
    source,_=manifest()
    stats=read(RUN/"summary.json")
    freeze=read(SAME/"summary.json")
    causal=read(ROOT/"check"/"verify.json")
    for v,prog,folder in ((stats,"stats",RUN),(freeze,"steps",SAME),(causal,"verify",ROOT/"check")):
        assert v["source"]==sha(ROOT/"finished.json")
        assert v["code"]==sha(Path(__file__).with_name("p2_x2_"+prog+".py"))
        for name,h in v.get("files",{}).items():
            assert sha(folder/name)==h
    check=verify_steps()
    group,delta=ledger()
    first=assess_transitions()
    bias=verify_bias()
    print(check,"max rank error",delta)
    for q in ("relapse","served","acute"):
        for k in ("all","xq_only"):
            key=f"damage_gated/{q}/{k}"
            print(key,group.get(key))
    print("FIRST LOSS",first["damage_gated/rq:aq/all"],first["damage_gated/rq:aq/other_held"])
    print("ONLY S",bias["damage_gated/served"])
    result=dict(receipts=check,source=sha(Path(__file__)),maximum=delta,ledger=group,loss=first,
                formula=bias,verify=causal,primary=sha(RUN/"summary.json"),intervention=sha(SAME/"summary.json"),
                gates={k:read(ROOT/f"gate_{k}.json")["tests"] for k in ("cpu","cuda")})
    payload=json.dumps(result,indent=1,allow_nan=False)
    with (DEST/(PREFIX+"_CHECK.json")).open("x",encoding="utf8") as f:
        f.write(payload)
    for src,label in ((RUN,""),(SAME,"_STEP")):
        shutil.copyfile(src/"summary.json",DEST/(PREFIX+label+".json"))
    for name in ("paths","pairs","dose","curves","retain","transitions","times","scores","states"):
        src=SAME if name=="states" else RUN
        shutil.copyfile(src/(name+".csv"),DEST/(PREFIX+"_"+name.upper()+".csv"))

"""X20 direct evaluation. Reconstruct rows and match the original X17 clustered estimands."""
import argparse
import csv
import json
import hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUN=ROOT/"archive/micro_direct_20261215"
X19=ROOT/"archive/micro_shift_20261215"
STEM="GENFP_MICRO_DIRECT_ADOPTION_2026-12-15"
OLD="GENFP_MICRO_SHARED_SHIFT_2026-12-15"
NEW=("direct",)
ARMS=("base","half","unit","l_path","state","ratio10","price","bare","anchor",*NEW)
PANELS=("legacy","42","150","300")
SIDES=("D","N","event")
T=defaultdict(list)
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def archive(name,digest):
    path=X19/"report"/(OLD+"_"+name+".csv")
    assert sha(path)==digest
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def training():
    gate=read(RUN/"gate.json")
    seal=read(RUN/"fit/sealed.json")
    assert seal["lock"]["gate"]==sha(RUN/"gate.json") and seal["lock"]["model"]==gate["lock"]
    assert gate["lock"]["parent"]==sha(X19/"release/complete.json")
    assert gate["lock"]["spec"]==sha(ROOT/"experiments/protocols"/(STEM+".md"))==sha(RUN/(STEM+".md"))
    for k,h in [("gate",gate["lock"]["gate"]),("model",gate["lock"]["code"]),("fit",seal["lock"]["code"])]:
        assert sha(HERE/f"p2_x20_{k}.py")==sha(RUN/f"p2_x20_{k}.py")==h
    for seed in ("0","1"):
        key="direct"+seed
        folder=RUN/"fit"/key
        doc=read(folder/"done.json")
        prev=X19/"fit"/("bare"+seed)
        ref=read(prev/"done.json")
        assert sha(folder/"done.json")==seal["jobs"][key] and doc["stamp"]==seal["lock"]
        assert doc["init"]==ref["init"]!=doc["head"] and doc["frozen"]==ref["frozen"]
        assert sha(folder/"e24.pt")==doc["model"] and sha(folder/"history.json")==doc["history"]
        assert doc["parent"]==sha(prev/"done.json") and ref["history"]==sha(prev/"history.json")
        log=read(folder/"history.json")
        assert len(log)==192 and all(all(x[k]==y[k] for k in ("ids","event","damaged","lr","step"))
            for x,y in zip(log,read(prev/"history.json"),strict=True))
        assert all(v["cost"]["all_systems"]==v["cost"]["equilibria"]==128 for v in log)
        np.testing.assert_allclose(log[0]["slopes"],gate["checks"][seed]["cpu"]["slopes"],atol=1.e-9,rtol=1.e-8)
        for epoch in range(24):
            batch=log[epoch*8:epoch*8+8]
            arr=lambda k:np.asarray([r[k] for r in batch])
            np.testing.assert_allclose(arr("move"),arr("planned")*arr("alpha"),atol=2.e-12,rtol=0)
            np.testing.assert_allclose(arr("theta"),1/(1+np.exp(-arr("eta"))),atol=1.e-12,rtol=0)
            T["TRAIN"].append(dict(seed=seed,epoch=epoch+1,loss=arr("losses").mean(),
                clips=arr("clips").sum(),fixes=arr("fixes").sum(),seconds=arr("seconds").sum(),
                max_grad=arr("raw").max(),norm=arr("net_norm").mean(),alpha=arr("alpha").mean(),
                tv=100*arr("move").mean(),theta=arr("theta").mean()))
            # Pre-clipping partial derivatives include all downstream feedback.
            damaged=np.array([[any(e[0]==j for e in r["event"]) for j in range(4)] for r in batch])
            slopes=arr("slopes")
            steps=np.arange(15)[None,:,None]
            for side,offset in (("D",0),("N",4)):
                part=slice(offset,offset+4)
                for damage in (False,True):
                    group=(damaged==damage)[:,None,:]
                    for phase,which in (("first",steps==0),("middle",(steps>0)&(steps<10)),("late",steps>=10)):
                        sel=group&which
                        if not sel.any():continue
                        values=slopes[:,:,part][sel]
                        T["SIGNAL"].append(dict(seed=seed,epoch=epoch+1,side=side,damage=int(damage),
                            phase=phase,n=len(values),raise_count=(values<0).sum(),lower_count=(values>0).sum(),
                            mean=values.mean(),absolute=np.abs(values).mean(),
                            eta=arr("eta")[:,:,part][sel].mean(),theta=arr("theta")[:,:,part][sel].mean(),
                            alpha=arr("alpha")[:,:,part][sel].mean()))


def controls(info,d):
    ok=d["ok"]
    before,after=ok[:-1],ok[1:]
    steps=np.arange(15)[:,None]
    exit=before&~after
    for j in range(15):
        row=dict(**info,t=j+1,n=ok.shape[1],ok=after[j].sum(),exits=exit[j].sum(),
          move=100*d["moves"][j].mean(),alpha=d["alpha"][j].mean(),shift=d["equivalent"][j].mean(),
          theta=d["theta"][j].mean(),relative=(d["power_t"][j+1]/d["power_t"][0]).mean())
        T["CURVE"].append(row)
    phases=dict(all=np.ones_like(before),first=steps==0,loose=d["margin"][:-1]>.02,
                thin=before&(d["margin"][:-1]<=.02),bad=~before,exits=exit,
                late=before&(steps>=10),late_all=steps>=10,early=steps<5)
    for k,sel in phases.items():
        sel=np.broadcast_to(sel,before.shape)
        if not sel.any():
            continue
        c=d["equivalent"][sel]
        a=d["theta"][sel]
        z=d["score_response"][sel]
        T["CONTROL"].append(dict(**info,phase=k,n=sel.sum(),served=(sel&after).sum(),after_loss=(exit&sel).sum(),
            theta=a.mean(),reach90=(a>=.9).sum(),shift=c.mean(),min_c=c.min(),max_c=c.max(),
            abs_c=np.abs(c).mean(),eta=d["eta"][sel].mean(),
            direct_slope=(a*(1-a)).mean(),alpha=d["alpha"][sel].mean(),sensitivity=z.mean(),
            flat=(z<1.e-6).sum(),tv=100*d["moves"][sel].mean(),plan=100*d["planned"][sel].mean()))


def collect():
    training()
    proof=read(RUN/"release/complete.json")
    assert sha(RUN/"fit/sealed.json")==proof["lock"]["seal"] and len(proof["jobs"])==8
    assert sha(HERE/"p2_x20_eval.py")==sha(RUN/"p2_x20_eval.py")==proof["lock"]["code"]
    index={}
    for r in archive("PATHS","73236b96b27672a9c77ba7ca103327365811167d7b2aaef513ef66eb5f9ff87d"):
        for k in ("T1","T15","ok1","ok5","ok","held","ever","failed","first","exit","n","unmet","j","rq_ok"):
            if r[k]!="":r[k]=int(r[k])
        for k in ("power","p0","relative","net","total","area","gap","rq_power","alpha","planned"):
            if r[k]!="":r[k]=float(r[k])
        if r["arm"]=="ratio10":index[r["seed"],r["batch"],r["side"],r["j"]]=r
        T["PATHS"].append(r)
    for arm in NEW:
        for seed in ("0","1"):
            doc=read(RUN/"fit"/(arm+seed)/"done.json")
            for part in ("small","D","N","event"):
                key=arm+seed+"_"+part
                f=RUN/"release"/(key+".json")
                assert sha(f)==proof["jobs"][key]
                info=read(f)
                assert info["head"]==doc["head"] and info["frozen"]==doc["frozen"]
                sig=proof["lock"].copy()
                assert info["hash"]==sha(f.with_suffix(".npz")) and info["lock"]==sig
                with np.load(f.with_suffix(".npz")) as z:
                    for tag,item in info["fields"].items():
                        record(arm,seed,tag,item,{k.split("/")[1]:z[k] for k in z if k.startswith(tag+"/")},index)
    assert len(T["COST"])==30 and len(T["PATHS"])==8493 and len(T["INITIAL"])==224


def record(arm,seed,tag,item,d,index):
    batch,side=tag.rsplit("_",1)
    panel=batch if batch.isdigit() else "legacy"
    meta=dict(arm=arm,panel=panel,side=side,batch=batch,seed=seed)
    hist=item["history"]
    labels=[(hist[e["graph_idx"]],e["occluded_edge"]) for e in item["events"]] if side=="event" else [(g,"") for g in hist]
    n=len(labels)
    assert n==item["n"] and item["writes"]==15 and item["calls"]["all_systems"]==item["calls"]["equilibria"]==16*n
    ok,p,margin,move=d["ok"],d["power_t"],d["margin"],d["moves"]
    assert np.array_equal(ok,d["gap_t"]<=1.e-6) and np.array_equal(ok,margin>=0)
    assert (p>0).all() and d["audit"].max()<1.e-8 and d["mass"].max()<3.e-12
    assert d["reconstruction"].max()<1.e-10
    assert np.abs(d["context"]).max()<=1+1.e-12
    np.testing.assert_allclose(d["theta"],1/(1+np.exp(-d["eta"])),atol=1.e-12,rtol=0)
    np.testing.assert_allclose(move,d["alpha"]*d["planned"],atol=2.e-12,rtol=0)
    T["COST"].append(dict(**meta,n=n,calls=16*n,peak=item["peak"],error=d["audit"].max(),
        reconstruct=d["reconstruction"].max(),mass=d["mass"].max(),fixes=len(item["fixes"]),
        seconds=item["seconds"],raw=item["raw"]))
    controls(meta,d)
    # Slope on the log-odds scale: a common score unit is not an adoption-logit unit.
    th=d["theta"]
    assert ((th>0)&(th<1)).all()
    rho=d["score_response"]/(th*(1-th))
    assert ((rho>=0)&(rho<1+1.e-8)).all()
    for phase,z in (("first",rho[0]),("late_all",rho[10:]),("all",rho)):
        lo,q1,med,q3,hi=np.quantile(z,[0,.25,.5,.75,1])
        T["RESPONSE"].append(dict(**meta,phase=phase,n=z.size,minimum=lo,q1=q1,
            median=med,q3=q3,maximum=hi))
    ratio=p/p[:1]
    for j,(graph,edge) in enumerate(labels):
        old=index[seed,batch,side,j]
        assert graph==old["graph"] and str(edge)==old["occluded"]
        np.testing.assert_allclose(p[0,j],old["p0"],rtol=1.e-9)
        o=ok[:,j]
        exits=np.flatnonzero(o[:-1]&~o[1:])+1
        win=o&(ratio[:,j]<1-1.e-8)
        T["PATHS"].append(dict(**meta,graph=graph,occluded=edge,j=j,T1=int(win[1]),T15=int(win[-1]),
            ok=int(o[-1]),ok1=int(o[1]),ok5=int(o[5]),held=int(o.any() and not len(exits)),
            ever=int(o.any()),first=int(o.argmax()) if o.any() else 16,exit=int(exits[0]) if len(exits) else 0,
            failed=(~o[1:]).sum(),gap=d["gap_t"][-1,j],area=d["gap_t"][1:,j].sum(),
            n=d["targets"][j],unmet=d["unmet_t"][-1,j],total=100*move[:,j].sum(),net=100*d["net"][j],
            p0=p[0,j],power=p[-1,j],relative=ratio[-1,j],states="".join(map(str,o.astype(int))),
            rq_ok=old["rq_ok"],rq_power=old["rq_power"],alpha=d["alpha"][:,j].mean(),
            planned=100*d["planned"][:,j].sum()))
        if side=="D":
            T["INITIAL"].append(dict(**meta,graph=graph,j=j,original=old["T1"],T1=int(win[1]),T15=int(win[-1]),
                served=int(o[1]),actual=ratio[1,j]-1,theta=d["theta"][0,j],alpha=d["alpha"][0,j],
                shift=d["equivalent"][0,j],eta=d["eta"][0,j],rho=rho[0,j],
                **{k[2:]:v[j] for k,v in d.items() if k.startswith("d_")},
                **{f"g{k}":v for k,v in enumerate(d["context"][0,j])}))


def response_and_outcomes():
    old=archive("INITIAL","779ef78737604e07821ef003c1de14b0981fbb9bb4e14953f0e4500ec8f8131b")
    lookup={(r["seed"],r["batch"],int(r["j"])):r for r in old if r["arm"]=="bare"}
    bounds=read(X19/"fit/bounds.json")
    for row in T["INITIAL"]:
        ref=lookup[row["seed"],row["batch"],row["j"]]
        assert ref["graph"]==row["graph"]
        for k in ("source","full","need90","need99","at90","at99","g0","g1","g2","g3"):
            np.testing.assert_allclose(row[k],float(ref[k]),rtol=1.e-8,atol=1.e-9)
        row.update(bare=float(ref["theta"]),bare_ok=int(ref["T1"]),
                   above_limit=int(row["shift"]>bounds["jobs"]["bare"+row["seed"]]["maximum"]))
    for panel in PANELS:
        for arm in ("ratio10","price","bare","anchor","direct"):
            paired=[r for r in T["PAIR"] if r["panel"]==panel and r["arm"]==arm]
            path=[r for r in T["PATHS"] if r["panel"]==panel and r["arm"]==arm]
            ds={(r["graph"],r["seed"]):r for r in path if r["side"]=="D"}
            ns={(r["graph"],r["seed"]):r for r in path if r["side"]=="N"}
            for seed in ("0","1","all"):
                subset=[r for r in paired if seed in ("all",r["seed"])]
                keys=[(r["graph"],r["seed"]) for r in subset]
                transitions=[sum(r["T1"]==a and r["T15"]==b for r in subset) for a in (0,1) for b in (0,1)]
                assert sum(transitions)==len(subset)
                n=[ns[k] for k in keys]
                T["TRANSITIONS"].append(dict(panel=panel,arm=arm,seed=seed,n=len(keys),
                    neither_endpoint=transitions[0],late_win=transitions[1],lost=transitions[2],both=transitions[3],
                    d_first=sum(ds[k]["T1"] for k in keys),d_end=sum(ds[k]["T15"] for k in keys),
                    n_first=sum(r["T1"] for r in n),n_end=sum(r["T15"] for r in n),
                    n_served=sum(r["ok"] for r in n),n_held=sum(r["held"] for r in n),
                    n_both=sum(ns[g,"0"]["ok"]*ns[g,"1"]["ok"] for g,s in keys if s=="0") if seed=="all" else None,
                    n_early=sum(0<r["exit"]<=5 for r in n),n_mid=sum(5<r["exit"]<=10 for r in n),
                    n_late=sum(r["exit"]>10 for r in n)))


def analyze():
    def avg(rows,k):
        return np.mean([z[k] for z in rows]) if rows else np.nan
    for part in PANELS:
        path=[v for v in T["PATHS"] if v["panel"]==part]
        gids=sorted({v["graph"] for v in path})
        n=len(gids)
        assert n==(40 if part=="legacy" else 24)
        idx={g:i for i,g in enumerate(gids)}
        w=np.vstack((np.ones(n),np.random.default_rng(1214).multinomial(n,[1/n]*n,5000)))
        lookup={}
        for arm in ARMS:
            by={s:[v for v in path if v["arm"]==arm and v["side"]==s] for s in SIDES}
            joint=[]
            for d,u in zip(by["D"],by["N"],strict=True):
                assert all(d[k]==u[k] for k in ("graph","seed","batch","j"))
                joint.append(dict(arm=arm,panel=part,seed=d["seed"],batch=d["batch"],j=d["j"],graph=d["graph"],
                       **{k:d[k]*u[k] for k in ("T1","T15","ok","held")}))
            T["PAIR"].extend(joint)
            by["pair"]=joint
            for s,items in by.items():
                lookup[arm,s]={(r["seed"],r["batch"],r["j"]):r for r in items}
            for seed in (("all",) if arm=="unit" else ("all","0","1")):
                b={s:[v for v in items if seed in ("all",v["seed"])] for s,items in by.items()}
                meta=dict(arm=arm,panel=part,seed=seed)
                j,e=b["pair"],b["event"]
                z={t:{q["graph"] for q in joint if q["seed"]==t and q["T15"]} for t in ("0","1")}
                inter=len(z["0"]&z["1"]) if seed=="all" and arm!="unit" else None
                summ=lambda a,k:sum(v[k] for v in a)
                T["VERDICT"].append(dict(**meta,n=len(j),T1=summ(j,"T1"),T15=summ(j,"T15"),both=inter,
                    pair_ok=summ(j,"ok"),D=summ(b["D"],"ok"),N=summ(b["N"],"ok"),events=len(e),
                    rescue1=summ(e,"ok1"),rescue5=summ(e,"ok5"),ever=summ(e,"ever"),end=summ(e,"ok"),
                    held=summ(e,"held"),win=summ(e,"T15")))
                for side in SIDES:
                    group=b[side]
                    safe=[r for r in group if r["ok"]]
                    T["PANELS"].append(dict(**meta,side=side,n=len(group),
                        **{k:summ(group,k) for k in ("T1","T15","ok1","ok5","ok","held","ever")},
                        **{k:avg(group,k) for k in ("total","net","gap","failed","area")},
                        alpha=avg(group,"alpha") if arm in ("state","ratio10","price","bare","anchor",*NEW) else None,
                        cover=100*(1-summ(group,"unmet")/summ(group,"n")),
                        safe_pct=100*np.expm1(np.mean([np.log(q["relative"]) for q in safe])) if safe else None))
        for side in SIDES:
            contenders=("price","ratio10","bare","anchor",*NEW)
            common=[i for i in lookup["price",side] if all(lookup[a,side][i]["ok"] for a in contenders)]
            for arm in contenders:
                z=[np.log(lookup[arm,side][i]["power"]/lookup["ratio10",side][i]["power"]) for i in common]
                T["COMMON"].append(dict(panel=part,side=side,arm=arm,n=len(z),
                                         pct=100*np.expm1(np.mean(z)) if z else None))
        def ci(x):
            sample=x[1:][np.isfinite(x[1:])]
            if not np.isfinite(x[0]) or not len(sample):
                return dict(value=None,lo=None,hi=None)
            lo,hi=np.quantile(sample,[.025,.975])
            return dict(value=x[0],lo=lo,hi=hi)
        contrasts=[(a,k) for a in NEW for k in ARMS if k!=a]
        if part=="legacy":
            contrasts+=[(a,"rq") for a in ARMS if a!="unit"]
        for a,k in contrasts:
            perf=[]
            for side in (*SIDES,"pair"):
                if side=="pair" and k=="rq":
                    continue
                group=lookup[a,side]
                meta=dict(arm=a,ref=k,panel=part,side=side)
                match=[]
                for (seed,b,i),x in group.items():
                    if k=="rq":
                        y=dict(ok=x["rq_ok"],power=x["rq_power"])
                    else:
                        y=lookup[k,side]["-1" if k=="unit" else seed,b,i]
                        assert x["graph"]==y["graph"]
                    match.append((idx[x["graph"]],x,y))
                if k!="rq":
                    if k!="unit" and side in ("pair","event"):
                        key="T15" if side=="pair" else "held"
                        both=np.zeros((n,4))
                        for (seed,b,i),x in group.items():
                            if seed!="0":
                                continue
                            left=all(group[s,b,i][key] for s in ("0","1"))
                            right=all(lookup[k,side][s,b,i][key] for s in ("0","1"))
                            both[idx[x["graph"]]]+=(left,right,left>right,left<right)
                        p=w@both
                        size=w@np.bincount([idx[r["graph"]] for r in group.values() if r["seed"]=="0"],
                                           minlength=n)
                        T["BOTH"].append(dict(**meta,metric=key,n=int(size[0]),arm_both=int(p[0,0]),
                            ref_both=int(p[0,1]),gain=int(p[0,2]),lost=int(p[0,3]),
                            **ci(100*(p[:,0]-p[:,1])/size)))
                    for field in (("T1","T15","ok","held") if side=="pair" else ("T1","T15","ok","ok1","held")):
                        mat=np.zeros((n,4))
                        for j,x,y in match:
                            diff=x[field]-y[field]
                            mat[j]+=(diff,1,diff==1,diff==-1)
                        m=w@mat
                        T["CHANGE"].append(dict(**meta,metric=field,n=int(m[0,1]),gain=int(m[0,2]),
                                            lost=int(m[0,3]),**ci(100*m[:,0]/m[:,1])))
                if side=="pair":
                    continue
                z=np.zeros((n,2))
                cheaper=0
                for j,x,y in match:
                    if x["ok"] and y["ok"]:
                        cheaper+=int(x["power"]<y["power"])
                        z[j]+=(np.log(x["power"]/y["power"]),1)
                m=w@z
                mu=np.divide(m[:,0],m[:,1],out=np.full(len(m),np.nan),where=m[:,1]>0)
                perf.append(mu)
                T["POWER"].append(dict(**meta,n=int(m[0,1]),cheaper=cheaper,**ci(100*np.expm1(mu))))
            T["POWER"].append(dict(arm=a,ref=k,panel=part,side="avg",n=None,
                                  **ci(100*np.expm1(np.mean(perf,axis=0)))))
    for row in T["VERDICT"]:
        if row["panel"]=="legacy" and row["seed"]=="all" and row["arm"]!="unit":
            a=row["arm"]
            perf=next(z for z in T["POWER"] if z["arm"]==a and z["side"]=="avg" and z["ref"]=="rq")
            low=min(z["T15"] for z in T["VERDICT"] if z["panel"]=="legacy"
                    and z["arm"]==a and z["seed"]!="all")
            row.update(rq=perf["value"],rq_high=perf["hi"],passed=bool(min(row["T1"],row["T15"])>=75
                and low>=36 and row["both"]>=35 and row["end"]>=108 and row["held"]>=68
                and perf["value"] is not None and perf["value"]<=-2 and perf["hi"]<0))

def export(dest):
    dest.mkdir(exist_ok=True)
    for key,items in T.items():
        with (dest/(STEM+"_"+key+".csv")).open("w",encoding="utf8",newline="") as f:
            columns=dict.fromkeys(k for item in items for k in item)
            w=csv.DictWriter(f,fieldnames=columns,lineterminator="\n")
            w.writeheader()
            w.writerows(items)



def verify():
    expected=archive("VERDICT","f55289973fb9c77a4778ff6b42a71a8cba3d22b63dbc17f4e06af3919edfb977")
    for v in T["VERDICT"]:
        if v["arm"] not in NEW:
            gold=next(z for z in expected if all(z[k]==v[k] for k in ("panel","seed","arm")))
            assert all(int(gold[k])==v[k] for k in ("T1","T15","D","N","ever","end","held","win"))
            assert v["both"] is None or int(gold["both"])==v["both"]
            if "rq" in v:
                np.testing.assert_allclose(float(gold["rq"]),v["rq"],atol=1.e-10)
        if v["seed"]=="all":
            print(*(v[k] for k in ("panel","arm","n","T1","T15","both","D","N","events","end","held")))
    for arm in NEW:
        panel={v["panel"]:v for v in T["VERDICT"] if v["arm"]==arm and v["seed"]=="all"}
        x,y=panel["legacy"],panel["300"]
        extra=x["held"]>=105 and y["held"]>=83 and y["T15"]>=32 and y["both"]>=15
        T["GATES"].append(dict(arm=arm,legacy_gate=x["passed"],extra=extra,combined=x["passed"] and extra,
          legacy_first=x["T1"],legacy_last=x["T15"],legacy_both=x["both"],legacy_end=x["end"],
          legacy_held=x["held"],rq=x["rq"],rq_upper=x["rq_high"],large_last=y["T15"],
          large_both=y["both"],large_end=y["end"],large_held=y["held"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--dest",default="report")
    parser.add_argument("--fit-only",action="store_true")
    args=parser.parse_args()
    if args.fit_only:
        training()
    else:
        collect()
        analyze()
        verify()
        response_and_outcomes()
    export(RUN/args.dest)

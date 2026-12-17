"""Post-seal, graph-paired statistics for X15. No simulator or training imports."""
from pathlib import Path
import argparse
import csv
import json
import hashlib
from collections import defaultdict
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREV=ROOT/"archive/micro_execute_20261215"
RUN=ROOT/"archive/micro_radius_20261215"
STEM="GENFP_MICRO_RADIUS_2026-12-15"
OLD="GENFP_MICRO_EXECUTION_2026-12-15"
T=defaultdict(list)
NEW=("ratio10","fixed","radius")
ARMS=("base","half","unit","l_path","constant","state",*NEW)
PANELS=("legacy","42","150","300")
SIDES=("D","N","event")
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
read=lambda f:json.loads(f.read_bytes())


def prior(k,digest):
    path=PREV/"report"/(OLD+"_"+k+".csv")
    assert sha(path)==digest
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def training():
    gate=read(RUN/"gate.json")
    lock=gate["lock"]
    assert lock["parent"]==sha(PREV/"fit/sealed.json")
    assert lock["spec"]==sha(ROOT/"experiments/protocols"/(STEM+".md"))==sha(RUN/(STEM+".md"))
    fit=read(RUN/"fit/sealed.json")
    assert fit["lock"]["gate"]==sha(RUN/"gate.json") and fit["lock"]["model"]==lock
    for part,h in (("model",lock["code"]),("gate",lock["gate"]),("fit",fit["lock"]["code"])):
        k=f"p2_x15_{part}.py"
        assert sha(HERE/k)==sha(RUN/k)==h
    assert len(fit["jobs"])==6
    for key,h in fit["jobs"].items():
        folder=RUN/"fit"/key
        meta=read(folder/"done.json")
        assert sha(folder/"done.json")==h and meta["stamp"]==fit["lock"]
        assert sha(folder/"e24.pt")==meta["model"] and meta["init"]!=meta["head"]
        assert sha(folder/"history.json")==meta["history"]
        src=PREV/"fit"/("state"+key[-1])
        old=read(src/"done.json")
        assert all(meta[k]==old[k] for k in ("init","frozen"))
        assert old["history"]==sha(src/"history.json")
        log=read(folder/"history.json")
        other=read(src/"history.json")
        assert len(log)==192 and all(all(x[t]==y[t] for t in ("ids","event","lr","damaged","step"))
                                 for x,y in zip(log,other,strict=True))
        assert all(v["cost"]["equilibria"]==v["cost"]["all_systems"]==128 for v in log)
        assert log[0]["e0"]==other[0]["e0"] if key.startswith("ratio10") else np.all(np.array(log[0]["radius"])==.01)
        for epoch in range(24):
            batch=log[epoch*8:epoch*8+8]
            array=lambda k:np.stack([v[k] for v in batch])
            m=array("pressure")
            alpha=array("alpha")
            b=array("radius")
            planned=array("planned")
            move=array("move")
            np.testing.assert_allclose(move,alpha*planned,atol=2.e-12,rtol=0)
            safe=m[:,:-1]>=0
            info=dict(arm=key[:-1],seed=key[-1],epoch=epoch+1,loss=array("losses").mean(),
                      clips=array("clips").sum(),fixes=array("fixes").sum(),max_norm=array("raw").max(),
                      seconds=array("seconds").sum(),served=(m[:,-1]>=0).sum())
            for label,idx in (("safe",safe),("deficit",~safe)):
                info[label]=idx.sum()
                for name,val in (("alpha",alpha),("planned",100*planned),("move",100*move),("b",100*b)):
                    if name!="b" or not key.startswith("ratio10"):
                        info[label+"_"+name]=val[idx].mean()
            T["TRAIN"].append(info)


def events(meta,g,trace):
    alpha,margin,pred,move,plan=(trace[k] for k in ("alpha","margin","pred","moves","planned"))
    ok=margin>=0
    crossed=ok[:-1]&~ok[1:]
    b=trace.get("radius")
    if meta["arm"]=="ratio10":
        b=None
    for start in (0,5,10):
        sl=slice(start,start+5)
        eligible=ok[:-1][sl]
        count=int(eligible.sum())
        item=dict(**meta,begin=start+1,end=start+5,n=count,exits=int(crossed[sl].sum()))
        if count:
            item.update(plan=100*plan[sl][eligible].mean(),move=100*move[sl][eligible].mean(),
                        alpha=alpha[sl][eligible].mean())
            if b is not None:
                item.update(b=100*b[sl][eligible].mean(),small=(plan[sl][eligible]<b[sl][eligible]).sum())
        T["WINDOW"].append(item)
    for j,(graph,edge) in enumerate(g):
        o=ok[:,j]
        p=trace["power_t"][:,j]
        a=alpha[:,j]
        out=np.flatnonzero(crossed[:,j])
        risk=(margin[:-1,j]>=0)&(margin[:-1,j]<=.02)
        row=dict(**meta,graph=graph,occluded=edge,j=j,start_alpha=a[0],mean_alpha=a.mean(),
                 first_loss=int(out[0]+1) if len(out) else 0,exits=len(out),
                 initial_tv=100*move[0,j],initial_plan=100*plan[0,j],power1=p[1]/p[0],
                 exits_flagged=(crossed[:,j]&(pred[:,j]<0)).sum(),thin=risk.sum())
        if b is not None:
            row.update(start_b=100*b[0,j],mean_b=100*b[:,j].mean())
        if len(out):
            t=out[0]
            for label,i in [("exit",t),("before",t-1),("after",t+1)]:
                if i<0 or i>=15 or (label=="before" and not o[i]):
                    continue
                row.update({label+"_a":a[i],label+"_M":100*plan[i,j],label+"_move":100*move[i,j],
                            label+"_margin":margin[i,j],label+"_pred":pred[i,j],label+"_ok":int(o[i+1])})
                if b is not None:
                    row[label+"_b"]=100*b[i,j]
        T["TIMING"].append(row)
    for t in range(15):
        row=dict(**meta,t=t+1,n=ok.shape[1],ok=ok[t+1].sum(),exits=crossed[t].sum(),
                 recover=(~ok[t]&ok[t+1]).sum(),move=100*move[t].mean(),plan=100*plan[t].mean(),
                 alpha=alpha[t].mean(),power=(trace["power_t"][t+1]/trace["power_t"][0]).mean())
        if b is not None:
            row["b"]=100*b[t].mean()
        T["STEP"].append(row)
    regions=dict(all=np.ones_like(crossed),loose=margin[:-1]>.02,thin=ok[:-1]&(margin[:-1]<=.02),
                 deficit=~ok[:-1],keep=ok[:-1]&ok[1:],exit=crossed,recover=~ok[:-1]&ok[1:])
    for region,sel in regions.items():
        if sel.any():
            info=dict(**meta,region=region,n=sel.sum(),alpha=alpha[sel].mean(),plan=100*plan[sel].mean(),
                      move=100*move[sel].mean(),flags=(sel&(pred<0)).sum(),unsafe=(sel&~ok[1:]).sum())
            if "actual_pred" in trace:
                info.update(eligible=sel[:-1].sum(),predicted=((trace["actual_pred"]<0)&sel[:-1]).sum())
            if b is not None:
                u=plan[sel]/b[sel]
                r=np.tanh(u)
                elasticity=np.divide(u*(1-r*r),r,out=np.ones_like(u),where=u>1.e-8)
                assert np.all((elasticity>=0)&(elasticity<=1.+1.e-10))
                info.update(b=100*b[sel].mean(),capped=(plan[sel]>b[sel]).sum(),
                            slope=np.mean(1-r*r),elasticity=elasticity.mean())
            T["CONTROL"].append(info)


def collect():
    training()
    seal=read(RUN/"release/complete.json")
    assert sha(RUN/"fit/sealed.json")==seal["lock"]["seal"]
    assert sha(HERE/"p2_x15_eval.py")==sha(RUN/"p2_x15_eval.py")==seal["lock"]["code"]
    assert sha(PREV/"release/complete.json")=="367017e4a5ff294f10d84f6f52e8d32d51892192d41141f95ade82a4dba84a6a"
    ref=prior("PATHS","55c894f90fa464884def7c427ce7d6529d848f134d160d2b8e0bd3c04a5ea172")
    index={}
    for r in ref:
        for k in ("T1","T15","ok1","ok5","ok","held","ever","failed","first","exit","n","unmet","j","rq_ok"):
            if r[k]!="":
                r[k]=int(r[k])
        for k in ("power","p0","relative","net","total","area","gap","rq_power","alpha","planned"):
            if r[k]!="":
                r[k]=float(r[k])
        if r["arm"]=="state":
            index[r["seed"],r["batch"],r["side"],r["j"]]=r
    T["PATHS"].extend(ref)
    for arm in ("state",*NEW):
        for seed in ("0","1"):
            k=arm+seed
            home=PREV if arm=="state" else RUN
            stamp=read(home/"release/complete.json")
            source=home/"release"/(k+".json")
            assert sha(source)==stamp["jobs"][k]
            doc=read(source)
            assert doc["compact"]==sha(source.with_suffix(".npz")) and doc["lock"]==stamp["lock"]
            if arm!="state":
                trained=read(home/"fit"/k/"done.json")
                assert doc["head"]==trained["head"] and doc["frozen"]==trained["frozen"]
            with np.load(source.with_suffix(".npz")) as z:
                blocks=defaultdict(dict)
                for name in z.files:
                    prefix,field=name.split("/")
                    blocks[prefix][field]=z[name]
            assert len(blocks)==15
            for prefix,d in blocks.items():
                field=doc["fields"][prefix]
                batch,side=prefix.rsplit("_",1)
                panel=batch if batch.isdigit() else "legacy"
                info=dict(arm=arm,seed=seed,panel=panel,batch=batch,side=side)
                hist=field["history"]
                labels=([(hist[e["graph_idx"]],e["occluded_edge"]) for e in field["events"]]
                        if side=="event" else [(h,"") for h in hist])
                events(info,labels,d)
                if arm=="state":
                    continue
                n=field["n"]
                assert field["calls"]["equilibria"]==field["calls"]["all_systems"]==n*16
                assert not field["calls"]["adjoints"] and field["writes"]==15 and len(labels)==n
                ok,move,plan,alpha,p,margin=(d[t] for t in ("ok","moves","planned","alpha","power_t","margin"))
                assert (p>0).all() and np.array_equal(ok,d["gap_t"]<=1.e-6) and np.array_equal(ok,margin>=0)
                assert d["mass"].max()<3.e-12 and d["audit"].max()<1.e-8
                assert not d["inputs"][...,1:3].any()
                np.testing.assert_allclose(move,plan*alpha,rtol=0,atol=2.e-12)
                if arm=="ratio10":
                    np.testing.assert_allclose(alpha,1/(1+np.exp(-d["z"])),atol=1.e-12,rtol=0)
                else:
                    b=.01*np.exp(d["z"])
                    if arm=="fixed":
                        assert np.ptp(b)<1.e-12 and not d["inputs"].any()
                    np.testing.assert_allclose(move,b*np.tanh(plan/b),rtol=0,atol=3.e-12)
                price=p/p[:1]
                g=.5+.5*np.tanh((margin[1:]-.02)/.04)
                future=1-((1-g)[::-1].cumsum(0)[::-1]-(1-g))/15
                score=(.02*np.logaddexp(0.,1-margin[1:]/.02)+1-g*future/(1+price[1:])).mean(0)
                np.testing.assert_allclose(score,d["loss"],rtol=1.e-9,atol=1.e-10)
                T["COST"].append(dict(**info,n=n,calls=n*16,writes=field["writes"],peak=field["peak"],
                    error=d["audit"].max(),fixes=len(field["corrections"]),seconds=field["seconds"],raw=field["raw"]))
                for j,(graph,edge) in enumerate(labels):
                    before=index[seed,batch,side,j]
                    assert before["graph"]==graph and str(edge)==before["occluded"]
                    np.testing.assert_allclose(p[0,j],before["p0"],rtol=1.e-9)
                    o=ok[:,j]
                    exits=np.flatnonzero(o[:-1]&~o[1:])+1
                    win=o&(price[:,j]<1-1.e-8)
                    T["PATHS"].append(dict(**info,graph=graph,occluded=edge,j=j,T1=int(win[1]),T15=int(win[-1]),
                        ok=int(o[-1]),ok1=int(o[1]),ok5=int(o[5]),held=int(o.any() and not len(exits)),
                        ever=int(o.any()),first=int(o.argmax()) if o.any() else 16,exit=int(exits[0]) if len(exits) else 0,
                        failed=(~o[1:]).sum(),gap=d["gap_t"][-1,j],area=d["gap_t"][1:,j].sum(),
                        n=d["targets"][j],unmet=d["unmet_t"][-1,j],total=100*move[:,j].sum(),net=100*d["net"][j],
                        p0=p[0,j],power=p[-1,j],relative=price[-1,j],states="".join(map(str,o.astype(int))),
                        rq_ok=before["rq_ok"],rq_power=before["rq_power"],alpha=alpha[:,j].mean(),
                        planned=100*plan[:,j].sum()))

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
                        alpha=avg(group,"alpha") if arm in ("constant","state",*NEW) else None,
                        cover=100*(1-summ(group,"unmet")/summ(group,"n")),
                        safe_pct=100*np.expm1(np.mean([np.log(q["relative"]) for q in safe])) if safe else None))
        for side in SIDES:
            contenders=("radius","state","fixed","ratio10")
            common=[i for i in lookup["radius",side] if all(lookup[a,side][i]["ok"] for a in contenders)]
            for arm in contenders:
                z=[np.log(lookup[arm,side][i]["power"]/lookup["state",side][i]["power"]) for i in common]
                T["COMMON"].append(dict(panel=part,side=side,arm=arm,n=len(z),
                                         pct=100*np.expm1(np.mean(z)) if z else None))
        def ci(x):
            sample=x[1:][np.isfinite(x[1:])]
            if not np.isfinite(x[0]) or not len(sample):
                return dict(value=None,lo=None,hi=None)
            lo,hi=np.quantile(sample,[.025,.975])
            return dict(value=x[0],lo=lo,hi=hi)
        contrasts=[("radius",k) for k in ARMS if k!="radius"]
        contrasts.extend(("ratio10",k) for k in ("state","constant","fixed","base","unit","half","l_path"))
        contrasts.append(("fixed","constant"))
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


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--dest",default="report")
    args=parser.parse_args()
    collect()
    assert len(T["COST"])==90 and len(T["PATHS"])==7599
    analyze()
    archive=prior("VERDICT","33489e163376f3cc3fd7867887216493749f08584ba105aca2dc0dee9d7702d7")
    for r in T["VERDICT"]:
        if r["seed"]=="all":
            print(*(r[k] for k in ("panel","arm","n","T1","T15","both","D","N","events","end","held")))
        if r["arm"] not in NEW:
            old=next(d for d in archive if d["panel"]==r["panel"] and d["seed"]==r["seed"] and d["arm"]==r["arm"])
            assert all(int(old[k])==r[k] for k in ("T1","T15","ever","end","held","win"))
            assert r["both"] is None or int(old["both"])==r["both"]
            if "rq" in r:
                np.testing.assert_allclose(float(old["rq"]),r["rq"],atol=1.e-10)
    export(RUN/args.dest)

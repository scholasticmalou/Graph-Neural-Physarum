"""X17 compact-packet verification and paired evaluation with X15 definitions."""
import argparse
import csv
import json
import hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUN=ROOT/"archive/micro_price_20261215"
PREV=ROOT/"archive/micro_radius_20261215"
STEM="GENFP_MICRO_ONE_PRICE_2026-12-15"
OLD="GENFP_MICRO_RADIUS_2026-12-15"
ARMS=("base","half","unit","l_path","state","ratio10","price")
PANELS=("legacy","42","150","300")
SIDES=("D","N","event")
T=defaultdict(list)
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def archive(k,digest):
    path=PREV/"report"/(OLD+"_"+k+".csv")
    assert sha(path)==digest
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def training():
    seal=read(RUN/"fit/sealed.json")
    gate=read(RUN/"gate.json")
    assert seal["lock"]["gate"]==sha(RUN/"gate.json") and seal["lock"]["model"]==gate["lock"]
    assert gate["lock"]["parent"]==sha(PREV/"release/complete.json")
    assert gate["lock"]["spec"]==sha(ROOT/"experiments/protocols"/(STEM+".md"))==sha(RUN/(STEM+".md"))
    for k,h in [("gate",gate["lock"]["source"]),("model",gate["lock"]["model"]),("fit",seal["lock"]["code"])]:
        filename=f"p2_x17_{k}.py"
        assert sha(HERE/filename)==sha(RUN/filename)==h
    for seed in ("0","1"):
        folder=RUN/"fit"/("price"+seed)
        proof=read(folder/"done.json")
        assert sha(folder/"done.json")==seal["jobs"]["price"+seed]
        assert proof["stamp"]==seal["lock"] and proof["init"]!=proof["head"]
        assert sha(folder/"e24.pt")==proof["model"] and sha(folder/"history.json")==proof["history"]
        old=PREV/"fit"/("ratio10"+seed)
        assert proof["parent"]==sha(old/"done.json")
        assert read(old/"done.json")["history"]==sha(old/"history.json")
        log=read(folder/"history.json")
        assert len(log)==192 and all(all(x[k]==y[k] for k in ("ids","event","damaged","lr","step"))
              for x,y in zip(log,read(old/"history.json"),strict=True))
        assert all(v["cost"]["all_systems"]==v["cost"]["equilibria"]==128 for v in log)
        for epoch in range(24):
            rows=log[epoch*8:epoch*8+8]
            arr=lambda k:np.asarray([r[k] for r in rows])
            np.testing.assert_allclose(arr("move"),arr("planned")*arr("alpha"),atol=2.e-12,rtol=0)
            T["TRAIN"].append(dict(seed=seed,epoch=epoch+1,loss=arr("losses").mean(),
              clips=arr("clips").sum(),fixes=arr("fixes").sum(),seconds=arr("seconds").sum(),
              max_grad=arr("raw").max(),coord=arr("coord_norm").mean(),step=arr("step_norm").mean(),
              alpha=arr("alpha").mean(),theta=arr("theta").mean(),tv=100*arr("move").mean(),
              sd=arr("theta").std(),served=(arr("pressure")[:,-1]>=0).sum()))


def controls(info,d):
    ok=d["ok"]
    before,after=ok[:-1],ok[1:]
    opened=d["theta"]
    prior=info["arm"]=="ratio10"
    exit=before&~after
    entry=~before&after
    for j in range(15):
        row=dict(**info,t=j+1,n=ok.shape[1],ok=after[j].sum(),exits=exit[j].sum(),
          recover=entry[j].sum(),move=100*d["moves"][j].mean(),alpha=d["alpha"][j].mean(),
          theta=opened[j].mean(),relative=(d["power_t"][j+1]/d["power_t"][0]).mean())
        if not prior:
            row.update(shift=d["mean_shift"][j].mean(),sensitivity=d["sensitivity"][j].mean())
        T["CURVE"].append(row)
    phases=dict(all=np.ones_like(before),first=np.arange(15)[:,None]==0,
                loose=d["margin"][:-1]>.02,thin=before&(d["margin"][:-1]<=.02),bad=~before,
                first_loss=exit&(exit.cumsum(0)==1),exits=exit,keep=before&after,back=entry,
                late=before&(np.arange(15)[:,None]>=10))
    for k,sel in phases.items():
        sel=np.broadcast_to(sel,before.shape)
        if not sel.any():
            continue
        r=dict(**info,phase=k,n=sel.sum(),low=(opened[sel]<.05).sum(),high=(opened[sel]>.95).sum(),
            served=(sel&after).sum(),pred_bad=(sel&(d["pred"]<0)).sum(),eligible=sel[:-1].sum(),
            realized_bad=(sel[:-1]&(d["actual_pred"]<0)).sum(),after_loss=(exit&sel).sum(),
            theta=opened[sel].mean(),alpha=d["alpha"][sel].mean(),
            plan=100*d["planned"][sel].mean(),tv=100*d["moves"][sel].mean())
        if not prior:
            r.update(price=d["price"][sel].mean(),shift=d["mean_shift"][sel].mean(),
                     sensitivity=d["sensitivity"][sel].mean(),flat=(d["sensitivity"][sel]<1.e-6).sum())
        T["CONTROL"].append(r)


def collect():
    training()
    proved=read(RUN/"release/complete.json")
    assert sha(RUN/"fit/sealed.json")==proved["lock"]["seal"] and len(proved["jobs"])==8
    assert sha(HERE/"p2_x17_eval.py")==sha(RUN/"p2_x17_eval.py")==proved["lock"]["code"]
    refs=archive("PATHS","c05b74004ba1b95572d50e87543f46de24be6edcd0c707615e57f76cc9a46d0f")
    critical=archive("STAGES","d4b42cbee36b40a10c21a251aae8557da1f3646115f153715da854a570d4114a")
    stages={(r["seed"],r["batch"],int(r["j"])):r for r in critical}
    index={}
    for r in refs:
        if r["arm"] not in ARMS:
            continue
        for k in ("T1","T15","ok1","ok5","ok","held","ever","failed","first","exit","n","unmet","j","rq_ok"):
            if r[k]!="":
                r[k]=int(r[k])
        for k in ("power","p0","relative","net","total","area","gap","rq_power","alpha","planned"):
            if r[k]!="":
                r[k]=float(r[k])
        if r["arm"]=="ratio10":
            index[r["seed"],r["batch"],r["side"],r["j"]]=r
        T["PATHS"].append(r)
    for seed in ("0","1"):
        folder=RUN/"fit"/("price"+seed)
        doc=read(folder/"done.json")
        prior=PREV/"release"/("ratio10"+seed+".npz")
        assert sha(prior.with_suffix(".json"))==read(PREV/"release/complete.json")["jobs"][prior.stem]
        assert sha(prior)==read(prior.with_suffix(".json"))["compact"]
        blocks={}
        for task in ("small","D","N","event"):
            key=f"price{seed}_{task}"
            f=RUN/"release"/(key+".json")
            assert sha(f)==proved["jobs"][key]
            info=read(f)
            assert info["head"]==doc["head"] and info["frozen"]==doc["frozen"]
            assert info["hash"]==sha(f.with_suffix(".npz")) and info["lock"]==proved["lock"]
            with np.load(f.with_suffix(".npz")) as z:
                for tag,item in info["fields"].items():
                    assert tag not in blocks
                    blocks[tag]=(item,{k.split("/")[1]:z[k] for k in z if k.startswith(tag+"/")})
        assert len(blocks)==15
        for tag,(item,d) in sorted(blocks.items()):
            batch,side=tag.rsplit("_",1)
            panel=batch if batch.isdigit() else "legacy"
            meta=dict(arm="price",panel=panel,side=side,batch=batch,seed=seed)
            hist=item["history"]
            labels=[(hist[e["graph_idx"]],e["occluded_edge"]) for e in item["events"]] if side=="event" else [(g,"") for g in hist]
            with np.load(prior) as z:
                base={k.split("/")[1]:z[k] for k in z if k.startswith(tag+"/")}
            n=len(labels)
            assert n==item["n"] and item["writes"]==15 and item["calls"]["all_systems"]==item["calls"]["equilibria"]==16*n
            ok,p,margin,move=d["ok"],d["power_t"],d["margin"],d["moves"]
            assert np.array_equal(ok,d["gap_t"]<=1.e-6) and np.array_equal(ok,margin>=0)
            assert (p>0).all() and d["audit"].max()<1.e-8 and d["mass"].max()<3.e-12
            np.testing.assert_allclose(d["x0"],base["x0"],atol=1.e-12,rtol=0)
            np.testing.assert_allclose(move,d["alpha"]*d["planned"],atol=2.e-12,rtol=0)
            np.testing.assert_allclose(p[0],base["power_t"][0],rtol=1.e-9)
            T["COST"].append(dict(**meta,n=n,calls=16*n,peak=item["peak"],error=d["audit"].max(),
                            mass=d["mass"].max(),fixes=len(item["fixes"]),seconds=item["seconds"],raw=item["raw"]))
            controls(meta,d)
            controls(dict(meta,arm="ratio10"),base)
            ratio=p/p[:1]
            g=.5+.5*np.tanh((margin[1:]-.02)/.04)
            future=1-((1-g)[::-1].cumsum(0)[::-1]-(1-g))/15
            score=(.02*np.logaddexp(0.,1-margin[1:]/.02)+1-g*future/(1+ratio[1:])).mean(0)
            np.testing.assert_allclose(score,d["loss"],rtol=1.e-9,atol=1.e-10)
            for j,(graph,edge) in enumerate(labels):
                prior_row=index[seed,batch,side,j]
                assert prior_row["graph"]==graph and str(edge)==prior_row["occluded"]
                o=ok[:,j]
                exits=np.flatnonzero(o[:-1]&~o[1:])+1
                win=o&(ratio[:,j]<1-1.e-8)
                T["PATHS"].append(dict(**meta,graph=graph,occluded=edge,j=j,T1=int(win[1]),T15=int(win[-1]),
                    ok=int(o[-1]),ok1=int(o[1]),ok5=int(o[5]),held=int(o.any() and not len(exits)),
                    ever=int(o.any()),first=int(o.argmax()) if o.any() else 16,exit=int(exits[0]) if len(exits) else 0,
                    failed=(~o[1:]).sum(),gap=d["gap_t"][-1,j],area=d["gap_t"][1:,j].sum(),
                    n=d["targets"][j],unmet=d["unmet_t"][-1,j],total=100*move[:,j].sum(),net=100*d["net"][j],
                    p0=p[0,j],power=p[-1,j],relative=ratio[-1,j],states="".join(map(str,o.astype(int))),
                    rq_ok=prior_row["rq_ok"],rq_power=prior_row["rq_power"],alpha=d["alpha"][:,j].mean(),
                    planned=100*d["planned"][:,j].sum()))
                if side=="D":
                    old=stages[seed,batch,j]
                    assert old["graph"]==graph
                    focus=("miss35" if panel=="legacy" and not prior_row["T1"] else
                           "flip10" if panel=="300" and float(old["original"])<0<=float(old["proposal"]) else "other")
                    T["FOCUS"].append(dict(panel=panel,batch=batch,seed=seed,j=j,graph=graph,focus=focus,
                        prior=prior_row["T1"],now=int(win[1]),served=int(o[1]),end=int(win[-1]),
                        prior_power=base["power_t"][1,j]/base["power_t"][0,j],relative=ratio[1,j],
                        theta_before=base["theta"][0,j],theta=d["theta"][0,j],
                        alpha_before=base["alpha"][0,j],alpha=d["alpha"][0,j],shift=d["mean_shift"][0,j],
                        price=d["price"][0,j],sensitivity=d["sensitivity"][0,j]))
    assert sum(r["focus"]=="miss35" for r in T["FOCUS"])==35
    assert sum(r["focus"]=="flip10" for r in T["FOCUS"])==10
    assert len(T["COST"])==30 and len(T["PATHS"])==5811
    initial=RUN/(STEM+"_INITIAL.csv")
    assert sha(initial)=="e1af476c5d09b495e4c84860b48b6204a8107eab5592b3914c8d92e4c77b1ec1"
    with initial.open(encoding="utf8",newline="") as f:
        slopes={(v["seed"],v["batch"],int(v["j"])):v for v in csv.DictReader(f)}
    assert len(slopes)==len(stages)==len(T["FOCUS"])==224
    for r in T["FOCUS"]:
        key=r["seed"],r["batch"],r["j"]
        v=slopes[key]
        old=stages[key]
        s,f,m,p,c,a=[float(v[k]) for k in ("source","full","uniform","proposal","placement","actual")]
        assert v["graph"]==r["graph"] and int(v["ok"])==r["served"] and s>0>f
        np.testing.assert_allclose([s,f,m,p,a,float(v["theta"]),float(v["alpha"])],
            [float(old["source"]),float(old["full"]),s+r["theta"]*(f-s),m+c,
             r["relative"]-1,r["theta"],r["alpha"]],rtol=0,atol=1.e-10)
        assert (a < -1.e-8 and int(v["ok"]))==r["now"]
        T["DIRECTION"].append(dict(**r,threshold=s/(s-f),uniform=m,proposal=p,placement=c,
             actual=a,rank_gain=int(m>=0>p),rank_loss=int(m<0<=p),finite_flip=int((p<0)!=(a<-1.e-8))))


def history_pairs():
    """Compare own histories without treating distinct states as matched actions."""
    def group(arm):
        return {(r["seed"],r["batch"],r["side"],r["j"]):r for r in T["PATHS"] if r["arm"]==arm}
    old=group("ratio10")
    for key,r in group("price").items():
        a=old[key]
        assert a["graph"]==r["graph"] and a["occluded"]==str(r["occluded"])
        out={k:r[k] for k in ("panel","side","seed","batch","j","graph","occluded")}
        for prefix,x in (("prior",a),("now",r)):
            for k in ("states","first","exit","ok","held","T15","total","power"):
                out[prefix+"_"+k]=x[k]
            for t in (5,10,15):
                z=x["states"][:t+1]
                out[prefix+"_held"+str(t)]=int("1" in z and "10" not in z)
            assert out[prefix+"_held15"]==x["held"]
        T["HISTORY"].append(dict(**out,held_change=r["held"]-a["held"],end_change=r["ok"]-a["ok"]))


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
                        alpha=avg(group,"alpha") if arm in ("state","ratio10","price") else None,
                        cover=100*(1-summ(group,"unmet")/summ(group,"n")),
                        safe_pct=100*np.expm1(np.mean([np.log(q["relative"]) for q in safe])) if safe else None))
        for side in SIDES:
            contenders=("price","ratio10","state","base")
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
        contrasts=[("price",k) for k in ARMS if k!="price"]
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
    parser.add_argument("--fit-only",action="store_true")
    args=parser.parse_args()
    if args.fit_only:
        training()
        export(RUN/args.dest)
    else:
        collect()
        history_pairs()
        analyze()
        expected=archive("VERDICT","2e219d72b3cc9e96d46592490911cf6717ff653401fd3bcc96d3c50aee4e5c00")
        for v in T["VERDICT"]:
            if v["seed"]=="all":
                print(*(v[k] for k in ("panel","arm","n","T1","T15","both","D","N","events","end","held")))
            if v["arm"]!="price":
                gold=next(z for z in expected if all(z[k]==v[k] for k in ("panel","seed","arm")))
                assert all(int(gold[k])==v[k] for k in ("T1","T15","D","N","ever","end","held","win"))
                assert v["both"] is None or int(gold["both"])==v["both"]
                if "rq" in v:
                    np.testing.assert_allclose(float(gold["rq"]),v["rq"],atol=1.e-10)
        export(RUN/args.dest)

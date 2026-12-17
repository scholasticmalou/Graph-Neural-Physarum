"""X14: align trajectories by original graph, event and seed before aggregation."""
import csv
import json
import hashlib
import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREV=ROOT/"archive/micro_dual_path_20261215"
RUN=ROOT/"archive/micro_execute_20261215"
STEM="GENFP_MICRO_EXECUTION_2026-12-15"
ARMS=("base","half","unit","l_path","constant","state")
PANELS=("legacy","42","150","300")
SIDES=("D","N","event")
T=defaultdict(list)
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
read=lambda f:json.loads(f.read_bytes())


def rows(p):
    with p.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def check_fit():
    stamp=read(RUN/"fit/sealed.json")
    parent=read(PREV/"release/complete.json")
    assert sha(PREV/"release/complete.json")=="3e20bf02e735176cd2018b3f9d681be4ceb13a6eaefc07aaf7f373cffb7f588b"
    gate=read(RUN/"gate.json")
    assert stamp["lock"]["gate"]==sha(RUN/"gate.json")
    assert gate["lock"]["parent"]==parent["lock"]
    assert stamp["lock"]["model"]==gate["lock"] and gate["delta"]<1.e-7
    assert gate["lock"]["spec"]==sha(ROOT/"experiments/protocols"/(STEM+".md"))==sha(RUN/(STEM+".md"))
    for part,digest in [("model",gate["lock"]["code"]),("gate",gate["lock"]["gate"]),
                        ("fit",stamp["lock"]["code"])]:
        f=f"p2_x14_{part}.py"
        assert sha(HERE/f)==sha(RUN/f)==digest
    for key,digest in stamp["jobs"].items():
        folder=RUN/"fit"/key
        doc=read(folder/"done.json")
        assert sha(folder/"done.json")==digest and stamp["lock"]==doc["stamp"]
        assert sha(folder/"e24.pt")==doc["model"] and doc["init"]!=doc["head"]
        assert sha(folder/"history.json")==doc["history"]
        seed=key[-1]
        old=PREV/"fit"/("l_path"+seed)
        assert read(old/"done.json")["state"]==doc["frozen"]
        log=read(folder/"history.json")
        assert len(log)==192
        assert all(all(a[k]==b[k] for k in ("lr","damaged","step","ids","event")) for a,b in
                   zip(log,read(old/"history.json"),strict=True))
        assert all(v["cost"]["all_systems"]==128 and v["cost"]["adjoints"]==0 for v in log)
        assert (np.array(log[0]["alpha"])==.5).all()
        for epoch in range(24):
            batch=log[epoch*8:epoch*8+8]
            e0=epoch==0
            occ=np.zeros((8,8),bool)
            for j,b in enumerate(batch):
                for i,_ in b["event"]:
                    occ[j,i]=occ[j,i+4]=True
            for name,sel in [("all",np.ones_like(occ)),("D",~occ&(np.arange(8)<4)),
                             ("N",~occ&(np.arange(8)>=4)),("event_D",occ&(np.arange(8)<4)),
                             ("event_N",occ&(np.arange(8)>=4))]:
                row=dict(arm=key[:-1],seed=seed,epoch=epoch+1,part=name,n=sel.sum())
                def take(k):
                    return np.array([v[k] for v in batch]).transpose(0,2,1)[sel]
                a,m=take("alpha"),take("pressure")
                assert np.allclose(take("move"),take("planned")*a,rtol=0,atol=2.e-12)
                row.update(alpha=a.mean(),sd=a.std(),first=a[:,0].mean(),late=a[:,5:].mean(),
                      served=(m[:,-1]>=0).sum(),loss=np.array([v["losses"] for v in batch])[sel].mean(),
                      tv=100*take("move").sum(1).mean(),proposed=100*take("planned").sum(1).mean())
                if name=="all":
                    row.update(clips=sum(v["clips"] for v in batch),sec=sum(v["seconds"] for v in batch),
                               fixes=sum(v["fixes"] for v in batch),norm=max(v["raw"] for v in batch))
                if e0 and sel[0].any():
                    grad=np.array(batch[0]["e0"])[:,sel[0]]
                    row.update(e0_n=grad.size,e0_open=(grad<0).sum(),e0_close=(grad>0).sum())
                T["TRAIN"].append(row)


def collect():
    check_fit()
    release=read(RUN/"release/complete.json")
    assert release["lock"]["seal"]==sha(RUN/"fit/sealed.json")
    assert release["lock"]["code"]==sha(HERE/"p2_x14_eval.py")==sha(RUN/"p2_x14_eval.py")
    assert len(release["jobs"])==7
    rq=ROOT/"archive/micro_feedback_20261215/report/GENFP_MICRO_COORDINATION_2026-12-15_PATHS.csv"
    assert sha(rq)=="332fce0700f67a297e8c046aa23dab96ecea60d82213c051412595156debcd3c"
    prior={(r["seed"],r["split"],int(r["index"]),r["side"]):r for r in rows(rq) if r["arm"]=="rq"}
    reference={}
    traces={}
    for arm in ARMS:
        home=(PREV if arm in ("base","l_path") else RUN)/"release"
        seal=read(home/"complete.json")
        for seed in (("-1",) if arm=="unit" else ("0","1")):
            key=arm+seed
            path=home/(key+".json")
            assert sha(path)==seal["jobs"][key]
            doc=read(path)
            assert doc["lock"]==seal["lock"] and doc["compact"]==sha(path.with_suffix(".npz"))
            if arm in ("constant","state"):
                assert doc["source"]["frozen"]==read(RUN/"fit"/key/"done.json")["frozen"]
            with np.load(path.with_suffix(".npz")) as z:
                for prefix,u in doc["fields"].items():
                    size,side=prefix.rsplit("_",1)
                    part=size if size.isdigit() else "legacy"
                    get=lambda field:z[prefix+"/"+field]
                    n=u["n"]
                    p,ok,margin,gap,move=[get(k) for k in ("power_t","ok","margin","gap_t","moves")]
                    assert u["calls"]["all_systems"]==16*n and u["writes"]==(0 if arm=="unit" else 15)
                    assert (p>0).all() and np.array_equal(ok,margin>=0) and np.array_equal(ok,gap<=1.e-6)
                    assert ok[0].all() if side!="event" else not ok[0].any()
                    meta=dict(arm=arm,seed=seed,panel=part,side=side,batch=size)
                    if prefix not in reference:
                        reference[prefix]=(u["history"],u["events"],p[0],get("x0"))
                    hist,ev,p0,x0=reference[prefix]
                    assert u["history"]==hist and u["events"]==ev
                    np.testing.assert_allclose(p[0],p0,rtol=1.e-8,atol=1.e-8)
                    np.testing.assert_allclose(get("x0"),x0,atol=1.e-12,rtol=0)
                    trace=dict(pre=ok[:-1],post=ok[1:],move=move,margin=margin[:-1],after=margin[1:],
                               power=p[1:],p0=p[:1].repeat(15,axis=0))
                    new=arm in ("constant","state")
                    if new:
                        trace.update({k:get(k) for k in ("alpha","planned","peak","pred","theta")})
                        trace.update({k.split("/")[1]:z[k] for k in z if k.startswith(prefix+"/no_")})
                        np.testing.assert_allclose(move,trace["alpha"]*trace["planned"],rtol=0,atol=2.e-12)
                        assert get("mass").max()<3.e-12 and get("audit").max()<1.e-8
                        if arm=="constant":
                            assert np.ptp(trace["alpha"])<1.e-12
                        if arm=="state":
                            init=traces["constant",seed,prefix]
                            np.testing.assert_allclose(trace["planned"][0],init["planned"][0],rtol=0,atol=1.e-12)
                    traces[arm,seed,prefix]=trace
                    T["COST"].append(dict(**meta,n=n,calls=u["calls"]["all_systems"],peak=u["peak"],
                         grads=u.get("grads",0),sec=u["seconds"],fixes=len(u["corrections"]),
                         error=get("audit").max() if new else None,origin="X12" if home.parent==PREV else "X14",
                         raw=u["raw"]))
                    ratio=p/p[:1]
                    win=ok&(ratio<1-1.e-8)
                    targets,unmet,net=get("targets"),get("unmet_t"),get("net")
                    for i in range(n):
                        graph=hist[ev[i]["graph_idx"] if ev else i]
                        o=ok[:,i]
                        exit_at=np.flatnonzero(o[:-1]&~o[1:])+1
                        first=int(np.argmax(o)) if o.any() else 16
                        row=dict(**meta,j=i,graph=graph,occluded=ev[i]["occluded_edge"] if ev else "",
                              T1=int(win[1,i]),T15=int(win[15,i]),ok=int(o[-1]),ok1=int(o[1]),ok5=int(o[5]),
                              held=int(o.any() and not len(exit_at)),ever=int(o.any()),first=first,
                              exit=int(exit_at[0]) if len(exit_at) else 0,
                              failed=(~o[1:]).sum(),gap=gap[-1,i],area=gap[1:,i].sum(),n=targets[i],
                              unmet=unmet[-1,i],total=100*move[:,i].sum(),net=100*net[i],p0=p[0,i],
                              power=p[-1,i],relative=ratio[-1,i],states="".join(map(str,o.astype(int))))
                        if part=="legacy" and seed!="-1":
                            b=prior[seed,("event_" if ev else "")+size,i,"D" if ev else side]
                            assert b["graph"]==graph
                            row.update(rq_ok=int(b["ok"]),rq_power=float(b["power"]))
                        if new:
                            row.update(alpha=trace["alpha"][:,i].mean(),planned=100*trace["planned"][:,i].sum())
                        T["PATHS"].append(row)
    return traces

def analyze(samples):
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
                        alpha=avg(group,"alpha") if arm in ("constant","state") else None,
                        cover=100*(1-summ(group,"unmet")/summ(group,"n")),
                        safe_pct=100*np.expm1(np.mean([np.log(q["relative"]) for q in safe])) if safe else None))
        def ci(x):
            sample=x[1:][np.isfinite(x[1:])]
            if not np.isfinite(x[0]) or not len(sample):
                return dict(value=None,lo=None,hi=None)
            lo,hi=np.quantile(sample,[.025,.975])
            return dict(value=x[0],lo=lo,hi=hi)
        contrasts=[(a,k) for a in ("state","constant") for k in ("base","half","unit","l_path","constant")
                   if a!=k]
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
                    for field in ("T1","T15","ok","held"):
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
                for j,x,y in match:
                    if x["ok"] and y["ok"]:
                        z[j]+=(np.log(x["power"]/y["power"]),1)
                m=w@z
                mu=np.divide(m[:,0],m[:,1],out=np.full(len(m),np.nan),where=m[:,1]>0)
                perf.append(mu)
                T["POWER"].append(dict(**meta,n=int(m[0,1]),**ci(100*np.expm1(mu))))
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
    inspect(samples)


def inspect(samples):
    for part in PANELS:
        for arm in ARMS:
            for side in SIDES:
                for seed in (("all",) if arm=="unit" else ("all","0","1")):
                    selection=[r for (a,s,k),r in samples.items() if a==arm and seed in (s,"all")
                        and k.endswith("_"+side) and (k==part+"_"+side if part!="legacy"
                        else k.startswith(("id_","ood_")))]
                    d={k:np.concatenate([z[k] for z in selection],1) for k in selection[0]}
                    meta=dict(panel=part,arm=arm,seed=seed,side=side)
                    regions={"all":np.ones_like(d["pre"]),"loose":d["margin"]>.02,
                             "thin":d["pre"]&(d["margin"]<=.02),"deficit":~d["pre"],
                             "exit":d["pre"]&~d["post"],"keep":d["pre"]&d["post"],
                             "recover":~d["pre"]&d["post"],"persist":~d["pre"]&~d["post"]}
                    if arm in ("constant","state"):
                        regions.update(alarm=d["pre"]&(d["pred"]<0),silent=d["pre"]&(d["pred"]>=0),
                                       missed=regions["exit"]&(d["pred"]>=0))
                    for j in range(15):
                        row=dict(**meta,t=j+1,n=d["post"].shape[1],ok=d["post"][j].sum(),
                            exits=regions["exit"][j].sum(),recovered=regions["recover"][j].sum(),
                            move=d["move"][j].mean()*100,ratio=(d["power"][j]/d["p0"][j]).mean())
                        if "alpha" in d:
                            row.update(alpha=d["alpha"][j].mean(),plan=d["planned"][j].mean()*100)
                        T["CURVE"].append(row)
                    if "alpha" not in d:
                        continue
                    for key,m in regions.items():
                        if not m.any():
                            continue
                        a=d["alpha"][m]
                        row=dict(**meta,region=key,n=int(m.sum()),alpha=a.mean(),sd=a.std(),
                            q10=np.quantile(a,.1),q90=np.quantile(a,.9),peak=d["peak"][m].mean(),
                            plan=d["planned"][m].mean()*100,move=d["move"][m].mean()*100,
                            pred_bad=(d["pred"][m]<0).sum(),unsafe=(~d["post"][m]).sum())
                        for k in d:
                            if k.startswith("no_"):
                                delta=a-d[k][m]
                                row[k]=np.abs(delta).mean()
                                row["signed_"+k[3:]]=delta.mean()
                        T["READOUT"].append(row)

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
    samples=collect()
    assert len(T["COST"])==165 and len(T["PATHS"])==4917
    analyze(samples)
    prior=rows(PREV/"report/GENFP_MICRO_DUAL_PATH_2026-12-15_VERDICT.csv")
    for r in T["VERDICT"]:
        if r["seed"]=="all":
            print(*(r[k] for k in ("panel","arm","n","T1","T15","both","D","N","events","end","held")))
        if r["arm"] in ("base","l_path"):
            old=next(d for d in prior if d["split"]==r["panel"] and d["seed"]==r["seed"] and d["arm"]==r["arm"])
            assert all(int(old[k])==r[k] for k in ("T1","T15","ever","end","held","win"))
            assert r["both"] is None or int(old["both"])==r["both"]
            if "rq" in r:
                np.testing.assert_allclose(float(old["rq"]),r["rq"],atol=1.e-10)
    export(RUN/args.dest)

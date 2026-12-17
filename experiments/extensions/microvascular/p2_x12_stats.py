"""Sealed paired analysis of dual pathway X12, from compact packets only."""
import csv
from pathlib import Path
import sys
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
STEM="GENFP_MICRO_DUAL_PATH_2026-12-15"
BASE=ROOT/"archive/micro_dual_path_20261215"
ARMS=("base","f_near","f_path","live","l_near","l_path")
SPLITS=("legacy","42","150","300")
DEST=Path(sys.argv[1])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
signatures={}


def emit(tag,rows):
    path=DEST/(STEM+"_"+tag+".csv")
    with path.open("x",encoding="utf8",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    signatures[path.name]=sha(path)


def avg(a):
    return float(np.mean(a)) if len(a) else None


def training():
    assert sha(BASE/"gate.json")=="245244a76ad79e7e8e504409bae345cbae6d74ec5ff259ab570975ecbcfb9e06"
    assert sha(BASE/"panels.json")=="4ef4c8d9ea10f500e0b7bcee50e5cd1cc3e1eadfccb9a832c360be3325ebde5e"
    gate=read(BASE/"gate.json")["lock"]
    assert gate["spec"]==sha(ROOT/"experiments/protocols"/(STEM+".md"))
    for k,v in gate["programs"].items():
        assert sha(HERE/k)==v
    stamp=read(BASE/"fit/sealed.json")
    assert stamp["lock"]["trainer"]==sha(HERE/"p2_x12_fit.py")
    allrows=[]
    for tag,digest in stamp["records"].items():
        f=BASE/"fit"/tag
        assert sha(f/"done.json")==digest
        meta=read(f/"done.json")
        assert sha(f/"e24.pt")==meta["file"] and meta["state"]!=meta["start"]
        assert sha(f/"history.json")==meta["history"]
        rows=read(f/"history.json")
        seed=meta["seed"]
        hist=read(ROOT/f"archive/micro_feedback_20261215/err_sq{seed}/history.json")
        assert len(rows)==len(hist)==192
        assert all(all(a[k]==b[k] for k in ("step","lr","ids","damaged","event"))
                   for a,b in zip(rows,hist))
        assert all(v["cost"]["all_systems"]==128 and v["mass"]<3.e-12 for v in rows)
        assert rows[0]["movement"]==0.
        for j in range(24):
            z=rows[8*j:8*(j+1)]
            vals={k:avg([r[k] for r in z]) for k in ("base","coord","clips","movement","loss","active")}
            allrows.append(dict(model=meta["arm"],seed=seed,epoch=j+1,**vals,raw=max(r["raw"] for r in z),
                         final=sum(r["final"] for r in z),fixes=sum(r["corrections"] for r in z),
                         seconds=sum(r["seconds"] for r in z)))
    emit("TRAIN",allrows)
    return stamp


def get_ref():
    file=ROOT/"archive/micro_feedback_20261215/report/GENFP_MICRO_COORDINATION_2026-12-15_PATHS.csv"
    assert sha(file)=="332fce0700f67a297e8c046aa23dab96ecea60d82213c051412595156debcd3c"
    with file.open(encoding="utf8") as f:
        return {(d["arm"],d["seed"],d["split"],int(d["index"]),d["side"]):d
                for d in csv.DictReader(f) if d["arm"] in ("rq","err_sq")}


def collect():
    train=training()
    history=get_ref()
    release=BASE/"release"
    meta=read(release/"complete.json")
    assert meta["lock"]["seal"]==sha(BASE/"fit/sealed.json")
    assert meta["lock"]["code"]==sha(HERE/"p2_x12_eval.py")
    asserts={}
    ref={}
    rows,points,ledger=[],[],[]
    for arm in ARMS:
        for seed in ("0","1"):
            key=arm+seed
            file=release/(key+".json")
            assert sha(file)==meta["jobs"][key]
            rec=read(file)
            assert rec["lock"]==meta["lock"] and rec["compact"]==sha(file.with_suffix(".npz"))
            if arm!="base":
                assert rec["state"]==read(BASE/"fit"/key/"done.json")["state"]
            with np.load(file.with_suffix(".npz")) as z:
                for prefix,item in rec["fields"].items():
                    size,panel=prefix.rsplit("_",1)
                    split=size if size.isdigit() else "legacy"
                    event=panel=="event"
                    n=item["n"]
                    assert item["writes"]==15 and item["calls"]["all_systems"]==n*16
                    get=lambda k:z[prefix+"/"+k]
                    x0=get("x0")
                    triple=(x0,get("initial_s"),get("initial_f"))
                    if arm=="base":
                        ref[seed,prefix]=triple
                    if arm in ("f_near","f_path"):
                        for a,b in zip(triple,ref[seed,prefix]):
                            np.testing.assert_array_equal(a,b)
                    if (prefix) not in asserts:
                        asserts[prefix]=(x0,get("power_t")[0],item["history"])
                    assert asserts[prefix][2]==item["history"]
                    np.testing.assert_array_equal(x0,asserts[prefix][0])
                    np.testing.assert_array_equal(get("power_t")[0],asserts[prefix][1])
                    log=dict(arm=arm,seed=seed,split=split,batch=size,panel=panel)
                    ledger.append(dict(**log,n=n,forward=n*16,adj=item["calls"]["adjoints"],
                                seconds=item["seconds"],fix=len(item["corrections"]),peak=item["peak"],raw=item["raw"]))
                    p=get("power_t")
                    gap,ok=get("gap_t"),get("ok")
                    np.testing.assert_array_equal(ok,gap<=1.e-6)
                    assert not get("err_abs")[0].any()
                    assert ok.shape==(16,n) and np.all(ok[0]==(not event))
                    ratio=p/p[0]
                    win=ok&(ratio<1-1.e-8)
                    margin,theta,B=get("margin"),get("theta"),get("B")
                    branch,near=get("dist"),get("near")
                    room=2*B*np.minimum(theta,1.-theta)
                    np.testing.assert_allclose(get("up")+get("down"),branch,rtol=1.e-10,atol=1.e-12)
                    assert (branch<=room+1.e-10).all()
                    if arm in ("base","live"):
                        assert not branch.any()
                    if not arm.endswith("path"):
                        assert near.max()<1.e-12
                    # Include only nondegenerate exchange envelopes in utilisation.
                    util=np.divide(branch,room,out=np.zeros_like(room),where=room>1.e-12)
                    vals={k:get(k) for k in ("mass","signal","up","down","direct","on","ordinary","motion",
                            "targets","unmet_t","net","exit","added","top","loss","neff")}
                    assert np.max(vals["mass"])<3.e-12
                    g=.5+.5*np.tanh((margin[1:]-.02)/.04)
                    suffix=1-((1-g)[::-1].cumsum(0)[::-1]-(1-g))/15
                    score=(.02*np.logaddexp(0.,1-margin[1:]/.02)+1-g*suffix/(1+ratio[1:])).mean(0)
                    np.testing.assert_allclose(score,vals["loss"],rtol=1.e-9,atol=1.e-10)
                    for j in range(n):
                        graph=item["history"][item["events"][j]["graph_idx"] if event else j]
                        sub=dict(**log,j=j,graph=graph)
                        good=ok[:,j]
                        onset=np.flatnonzero(good[:-1]&~good[1:])
                        end=int(vals["exit"][j])
                        assert end==(-1 if not len(onset) else onset[0])
                        held=int(good.any() and not len(onset))
                        first=int(good.argmax()) if good.any() else 16
                        stable=int(np.flatnonzero(~good)[-1]+1) if not good.all() else 0
                        rqok=rqp=None
                        if split=="legacy":
                            idx=(seed,("event_" if event else "")+size,j,"D" if event else panel)
                            orig=history["err_sq",*idx]
                            baseline=history["rq",*idx]
                            assert orig["graph"]==baseline["graph"]==graph
                            if arm=="base":
                                assert orig["states"]=="".join(map(str,good.astype(int)))
                            rqok,rqp=int(baseline["ok"]),float(baseline["power"])
                        rows.append(dict(**sub,ok=int(good[-1]),ever=int(good.any()),first=first,
                             held=held,stable=stable,T1=int(win[1,j]),T15=int(win[-1,j]),
                             ok1=int(good[1]),to_end=int(good[5:].all()),failed=int((~good[1:]).sum()),
                             targets=int(vals["targets"][j]),unmet=int(vals["unmet_t"][-1,j]),
                             area=gap[1:,j].sum(),p0=p[0,j],power=p[-1,j],relative=ratio[-1,j],
                             rate=np.mean(ratio[1:,j]),total=vals["motion"][:,j].sum(),net=vals["net"][j],
                             adjust=branch[:,j].sum(),up=vals["up"][:,j].sum(),down=vals["down"][:,j].sum(),
                             near=near[:,j].sum(),shifted=int((branch[:,j]>1.e-9).sum()),
                             budget=room[:,j].sum(),ordinary=vals["ordinary"][:,j].sum(),dose=theta[:,j].mean(),
                             exit=end,added=int(vals["added"][j]),ceiling=int(vals["top"][j]),
                             outside=int(end>=0 and vals["on"][end,j]==0),
                             cost=score[j],rq_ok=rqok,rq_power=rqp,states="".join(map(str,good.astype(int)))))
                        for t in range(15):
                            points.append(dict(**sub,t=t,pre=int(good[t]),post=int(good[t+1]),m=margin[t,j],
                                 next_m=margin[t+1,j],short=gap[t+1,j],power=p[t+1,j],theta=theta[t,j],
                                 room=room[t,j],adjust=branch[t,j],util=util[t,j],near=near[t,j],on=vals["on"][t,j],
                                 move=vals["motion"][t,j],logit=vals["direct"][t,j],msg=vals["signal"][t,j]))
    assert len(ledger)==180 and len(rows)==5364
    emit("LEDGER",ledger)
    emit("PATHS",rows)
    emit("STEPS",points)
    return rows,ledger


def summary(rows):
    scores,stats,pairs=[],[],[]
    for split in SPLITS:
        for arm in ARMS:
            for seed in ("all","0","1"):
                bag=[v for v in rows if v["split"]==split and v["arm"]==arm and seed in (v["seed"],"all")]
                blocks={s:[r for r in bag if r["panel"]==s] for s in ("D","N","event")}
                ids=lambda z:(z["graph"],z["seed"])
                nrows={ids(v):v for v in blocks["N"]}
                joint=[]
                for item in blocks["D"]:
                    n=nrows[ids(item)]
                    result={k:int(item[k] and n[k]) for k in ("ok","T1","T15","held")}
                    joint.append(dict(arm=arm,split=split,seed=item["seed"],panel="pair",
                                      graph=item["graph"],batch=item["batch"],j=item["j"],**result))
                if seed=="all":
                    pairs.extend(joint)
                final={s:{r["graph"] for r in joint if r["T15"] and r["seed"]==s} for s in ("0","1")}
                ev=blocks["event"]
                win=sum(v["T15"] for v in joint)
                common=len(final["0"]&final["1"]) if seed=="all" else None
                scores.append(dict(split=split,arm=arm,seed=seed,n=len(joint),T1=sum(v["T1"] for v in joint),
                    T15=win,paired=sum(v["ok"] for v in joint),s0=len(final["0"]),s1=len(final["1"]),
                    both=common,events=len(ev),end=sum(v["ok"] for v in ev),ever=sum(v["ever"] for v in ev),
                    held=sum(v["held"] for v in ev),win=sum(v["T15"] for v in ev)))
                for side,b in blocks.items():
                    common=[r for r in b if r["ok"]]
                    names=("first","stable","area","failed","total","net","adjust","near","ordinary",
                           "up","down","dose","shifted","budget","cost")
                    aggr={k:avg([r[k] for r in b]) for k in names}
                    util=aggr["adjust"]/aggr["budget"] if aggr["budget"] else 0.
                    exits=sum(v["exit"]>=0 for v in b)
                    stats.append(dict(split=split,arm=arm,seed=seed,side=side,n=len(b),
                      **{k:sum(v[k] for v in b) for k in ("ok1","ok","ever","held","T1","T15","added","outside","ceiling")},
                      exits=exits,cover=100-100*sum(r["unmet"] for r in b)/sum(r["targets"] for r in b),
                      safe_pct=float(100*np.expm1(np.mean(np.log([v["relative"] for v in common])))) if common else None,
                      util=util,**aggr))
    emit("PAIRS",pairs)
    emit("PANELS",stats)
    return scores,pairs


def paired(rows,pairs,scores):
    changes=[]
    powers=[]
    match=[("f_near","base"),("f_path","base"),("live","base"),("l_near","base"),("l_path","base"),
           ("f_path","f_near"),("l_path","l_near"),("l_near","live"),("l_path","live"),
           ("l_near","f_near"),("l_path","f_path")]
    for split in SPLITS:
        bag=[r for r in [*rows,*pairs] if r["split"]==split]
        graphs=sorted({r["graph"] for r in bag})
        n=len(graphs)
        assert n==(40 if split=="legacy" else 24)
        index={g:j for j,g in enumerate(graphs)}
        w=np.vstack([np.ones(n),np.random.default_rng(1214).multinomial(n,[1/n]*n,size=5000)])
        def bounds(x):
            valid=np.isfinite(x[1:])
            if not np.isfinite(x[0]) or not valid.any():
                return dict(value=None,lo=None,hi=None)
            return dict(value=x[0],lo=np.nanquantile(x[1:],.025),hi=np.nanquantile(x[1:],.975))
        def select(arm,side):
            return {(t["seed"],t["batch"],t["j"]):t for t in bag if t["arm"]==arm and t["panel"]==side}
        for arm,ref in match+([(a,"rq") for a in ARMS] if split=="legacy" else []):
            results=[]
            for side in ("D","N","event","pair"):
                if ref=="rq" and side=="pair":
                    continue
                a=select(arm,side)
                b=select(ref,side) if ref!="rq" else None
                info=dict(split=split,arm=arm,ref=ref,panel=side)
                if b is not None:
                    assert a.keys()==b.keys() and all(a[k]["graph"]==b[k]["graph"] for k in a)
                    for field in ("T1","T15","ok","held"):
                        mat=np.zeros((n,4))
                        for k,r in a.items():
                            delta=r[field]-b[k][field]
                            mat[index[r["graph"]]]+=(delta,1,delta==1,delta==-1)
                        y=w@mat
                        changes.append(dict(**info,metric=field,n=int(y[0,1]),gain=int(y[0,2]),lost=int(y[0,3]),
                                            **bounds(100*y[:,0]/y[:,1])))
                if side=="pair":
                    continue
                agg=np.zeros((n,2))
                for k,r in a.items():
                    good,base=(b[k]["ok"],b[k]["power"]) if b else (r["rq_ok"],r["rq_power"])
                    if good and r["ok"]:
                        agg[index[r["graph"]]]+=(np.log(r["power"]/base),1)
                sums=w@agg
                mu=np.divide(sums[:,0],sums[:,1],out=np.full(len(sums),np.nan),where=sums[:,1]>0)
                results.append(mu)
                powers.append(dict(**info,n=int(sums[0,1]),**bounds(100*np.expm1(mu))))
            powers.append(dict(split=split,arm=arm,ref=ref,panel="avg",n="",
                          **bounds(100*np.expm1(np.mean(results,axis=0)))))
    for row in scores:
        row.update(rq=None,rq_high=None,passed=None)
        if row["split"]=="legacy" and row["seed"]=="all":
            entry=next(r for r in powers if r["arm"]==row["arm"] and r["ref"]=="rq" and r["panel"]=="avg")
            ok=(min(row["T1"],row["T15"])>=75 and min(row["s0"],row["s1"])>=36 and row["both"]>=35
                and row["end"]>=108 and row["held"]>=68 and entry["value"] is not None
                and entry["value"]<=-2 and entry["hi"]<0)
            row.update(rq=entry["value"],rq_high=entry["hi"],passed=ok)
    emit("VERDICT",scores)
    emit("CHANGES",changes)
    emit("POWER",powers)
    for v in scores:
        if v["seed"]=="all":
            print(*(v[k] for k in ("split","arm","T1","T15","both","end","held","win","rq","passed")))


if __name__=="__main__":
    DEST.mkdir(parents=True,exist_ok=False)
    rows,ledger=collect()
    scores,pairs=summary(rows)
    paired(rows,pairs,scores)
    history={k:sum(a[k] for a in ledger) for k in ("n","forward","adj","seconds","fix")}
    history.update(code=sha(Path(__file__)),manifest=signatures,seal=sha(BASE/"release/complete.json"),
                   max_residual=max(a["peak"] for a in ledger))
    with (DEST/(STEM+"_AUDIT.json")).open("x",encoding="utf8") as fp:
        json.dump(history,fp,indent=1,allow_nan=False)

"""X16 summary. Audit the signed raw/compact relationships before making any table."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import hashlib
import argparse
import csv
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
X12=ROOT/"archive/micro_dual_path_20261215"
X15=ROOT/"archive/micro_radius_20261215"
BASE=ROOT/"archive/micro_components_20261215"
STEM="GENFP_MICRO_COMPONENTS_2026-12-15"
PARENT=X15/"release"/"complete.json"
CLOSED=("s","f","mix","soft","half","path","raw")
FIVE=("s","f","mix","soft","path")
T=defaultdict(list)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
assert sha(PARENT)=="a49bec44e26479cd64eccffb203f566e9acc32cf687605a500e52c9cedce8044"
assert sha(X12/"release/complete.json")=="3e20bf02e735176cd2018b3f9d681be4ceb13a6eaefc07aaf7f373cffb7f588b"
assert sha(BASE/(STEM+".md"))==sha(ROOT/"experiments/protocols"/(STEM+".md"))


def load(file):
    with np.load(file) as z:
        return {k:z[k] for k in z.files}


def reference(path,key):
    rec=path/"release"/(key+".json")
    assert sha(rec)==read(rec.parent/"complete.json")["jobs"][key]
    m=read(rec)
    assert m["compact"]==sha(rec.with_suffix(".npz"))
    return m,load(rec.with_suffix(".npz"))


def verified(kind):
    folder=BASE/kind
    info=read(folder/"complete.json")
    lock=info["lock"]
    code=f"p2_x16_{kind}.py"
    assert sha(HERE/code)==sha(BASE/code)==lock["code" if kind=="closed" else "program"]
    orig=lock if kind=="closed" else lock["parent"]
    assert orig["spec"]==sha(BASE/(STEM+".md")) and orig["parent"]==sha(PARENT)
    assert orig["code"]==sha(HERE/"p2_x16_closed.py")
    assert len(info["jobs"])==(12 if kind=="closed" else 14)
    for key,digest in info["jobs"].items():
        path=folder/(key+".json")
        meta=read(path)
        assert sha(path)==digest and meta["lock"]==lock
        assert meta["hash"]==sha(path.with_suffix(".npz"))
        for label,part in (meta["detail"].items() if kind=="closed" else [(key,meta)]):
            cost=part["cost"]
            assert cost["all_systems"]==cost["equilibria"] and cost["adjoints"]==0
            T["COST"].append(dict(kind=kind,key=key,panel=label,seconds=part["seconds"],
                solves=cost["all_systems"],peak=cost["peak_mass"],fixes=part.get("fixes",0),full=part["raw"]))
        yield key,meta,load(path.with_suffix(".npz"))


def avg(values):
    return float(np.mean(values)) if len(values) else None


def interval(values):
    finite=values[np.isfinite(values)]
    if len(finite):
        return dict(lo=np.quantile(finite,.025),hi=np.quantile(finite,.975))
    return dict(lo=None,hi=None)


def paired(arm,ref,metric,graphs,x,y,about,continuous=False):
    cluster,inv=np.unique(graphs,return_inverse=True)
    n=len(cluster)
    w=np.random.default_rng(1214).multinomial(n,np.full(n,1/n),size=5000)
    z=x.astype(float)-y
    if not continuous:
        z*=100
    values=w@np.bincount(inv,weights=z)/(w@np.bincount(inv))
    return dict(**about,arm=arm,ref=ref,metric=metric,n=len(x),graphs=n,gain=int((z>0).sum()),
                lost=int((z<0).sum()),value=z.mean(),**interval(values))


def summarize_closed(ref):
    samples={}
    for key,meta,d in verified("closed"):
        name,seed=key[:-1],int(key[-1])
        old,values=ref[seed]
        assert old["full"]==meta["weight"]
        for side in ("D","N","event"):
            prefix="300_"+side+"/"
            m={k.split("/")[1]:v for k,v in d.items() if k.startswith(side+"/")}
            assert np.array_equal(m["initial"],values[prefix+"x0"])
            np.testing.assert_allclose(m["power"][0],values[prefix+"power_t"][0],rtol=1.e-10)
            if name=="path":
                for k,source in [("power","power_t"),("alpha","alpha"),("move","moves"),("ok","ok")]:
                    np.testing.assert_allclose(m[k],values[prefix+source],atol=1.e-10,rtol=1.e-9)
            samples[name,seed,side]=m
    for seed in range(2):
        doc,r=reference(X12,"l_path"+str(seed))
        for side in ("D","N","event"):
            tag="300_"+side
            assert doc["fields"][tag]["history"]==ref[seed][0]["fields"][tag]["history"]
            assert doc["fields"][tag]["events"]==ref[seed][0]["fields"][tag]["events"]
            fields={k:r[tag+"/"+v] for k,v in [("power","power_t"),("gap","gap_t"),("ok","ok"),
                    ("move","moves"),("margin","margin"),("net","net"),("theta","theta")]}
            fields["alpha"]=np.ones_like(fields["move"])
            samples["raw",seed,side]=fields
    for arm in CLOSED:
        for seed in (0,1):
            for side in ("D","N","event"):
                m=samples[arm,seed,side]
                power,ok=m["power"],m["ok"]
                assert np.array_equal(m["gap"]<=1.e-6,ok)
                assert np.array_equal(m["margin"]>=0,ok)
                assert (power>0).all()
                ratio=power/power[:1]
                benefit=ok&(ratio<1-1.e-8)
                kept=np.logical_and.accumulate(~(ok[:-1]&~ok[1:]),axis=0)&ok[1:]
                ids=ref[seed][0]["fields"]["300_"+side]
                for j in range(power.shape[1]):
                    index=ids["events"][j]["graph_idx"] if side=="event" else j
                    T["PATHS"].append(dict(arm=arm,seed=seed,side=side,j=j,graph=ids["history"][index],
                      states="".join(map(str,ok[:,j].astype(int))),T1=int(benefit[1,j]),T15=int(benefit[-1,j]),
                      ok1=int(ok[1,j]),ok5=int(ok[5,j]),end=int(ok[-1,j]),ever=int(ok[:,j].any()),
                      held=int(kept[-1,j]),power=power[-1,j],relative=ratio[-1,j],gap=m["gap"][-1,j],
                      area=m["gap"][1:,j].sum(),alpha=m["alpha"][:,j].mean(),
                      theta=.5 if arm=="half" else m["theta"][:,j].mean(),net=100*m["net"][j],
                      tv=100*m["move"][:,j].sum()))
                for t in range(15):
                    T["CURVE"].append(dict(arm=arm,seed=seed,side=side,t=t+1,n=ok.shape[1],
                        ok=ok[t+1].sum(),held=kept[t].sum(),win=benefit[t+1].sum(),
                        alpha=m["alpha"][t].mean(),tv=m["move"][t].mean()*100,power=ratio[t+1].mean()))
    by={}
    for arm in CLOSED:
        for seed in ("both",0,1):
            d={s:[r for r in T["PATHS"] if r["arm"]==arm and r["side"]==s and seed in (r["seed"],"both")]
               for s in ("D","N","event")}
            for s,rows in d.items():
                T["SIDES"].append(dict(arm=arm,seed=seed,side=s,n=len(rows),
                  **{k:sum(r[k] for r in rows) for k in ("T1","T15","ok1","ok5","end","held","ever")},
                  **{k:avg([r[k] for r in rows]) for k in ("tv","net","area","gap","alpha","theta")}))
            d["pair"]=[]
            for x,y in zip(d["D"],d["N"],strict=True):
                assert x["graph"]==y["graph"] and x["seed"]==y["seed"]
                d["pair"].append(dict(graph=x["graph"],seed=x["seed"],
                    **{k:x[k]*y[k] for k in ("T1","T15","held","end")}))
            if seed=="both":
                by[arm]=d
            def total(side,k):
                return sum(r[k] for r in d[side])
            def both(side,k):
                if seed=="both":
                    m=np.array([r[k] for r in d[side]]).reshape(2,-1)
                    return m.all(0).sum()
            T["CLOSED"].append(dict(arm=arm,seed=seed,T1=total("pair","T1"),T15=total("pair","T15"),
                inter=both("pair","T15"),D=total("D","end"),N=total("N","end"),Nkeep=total("N","held"),
                urgent=total("event","ok1"),early=total("event","ok5"),ever=total("event","ever"),
                end=total("event","end"),held=total("event","held"),both=both("event","held"),
                win=total("event","T15")))
    for arm,v in by.items():
        if arm=="path":
            continue
        for side in ("D","N","event","pair"):
            a,b=by["path"][side],v[side]
            groups=np.array([z["graph"] for z in a])
            assert all(i["graph"]==j["graph"] and i["seed"]==j["seed"] for i,j in zip(a,b,strict=True))
            for k in ("T1","T15","held","end"):
                x,y=(np.array([r[k] for r in rows]) for rows in (a,b))
                T["EFFECT"].append(paired("path",arm,k,groups,x,y,dict(side=side)))
            if side=="pair":
                continue
            safe=[(i,j) for i,j in zip(a,b) if i["end"] and j["end"]]
            if safe:
                ids,x,y=zip(*[(i["graph"],np.log(i["power"]),np.log(j["power"])) for i,j in safe])
                row=paired("path",arm,"power",ids,np.array(x),np.array(y),dict(side=side),True)
                for k in ("value","lo","hi"):
                    row[k]=100*np.expm1(row[k])
                T["EFFECT"].append(row)


def same_records(ref):
    path=X15/"report/GENFP_MICRO_RADIUS_2026-12-15_STAGES.csv"
    with path.open(encoding="utf8") as f:
        stage={(r["batch"],int(r["seed"]),int(r["j"])):r for r in csv.DictReader(f)}
    assert len(stage)==224
    data=defaultdict(list)
    for name,meta,z in verified("same"):
        batch,side,s=name.rsplit("_",2)
        seed=int(s)
        a,r=ref[seed]
        pre=batch+"_"+side
        field=a["fields"][pre]
        assert meta["source"]==field["raw"] and meta["weight"]==a["full"]
        n=meta["graphs"]
        h=meta["steps"]
        assert meta["cost"]["equilibria"]==19*n*h
        assert all(v.shape==(h,n) and np.isfinite(v).all() for v in z.values())
        def get(k):
            return r[pre+"/"+k]
        prevok=get("ok")[:h]
        actual=get("ok")[1:h+1]
        assert np.array_equal(z["ref_bad"]==0,actual)
        assert np.array_equal(z["path_dose_bad"]==0,actual)
        assert np.array_equal(z["pre_bad"]==0,prevok)
        np.testing.assert_allclose(z["path_dose_power"],get("power_t")[1:h+1],rtol=1.e-9)
        np.testing.assert_allclose(z["move"],get("moves")[:h],atol=2.e-12,rtol=0)
        for arm in FIVE:
            np.testing.assert_allclose(z[arm+"_equal_tv"],z["same"],atol=3.e-12,rtol=0)
        if side=="D":
            for j in range(n):
                obj=stage[batch,seed,j]
                for arm,col in [("s","source"),("f","full"),("soft","original"),("path","proposal")]:
                    rate=z[arm+"_raw_power"][0,j]/z["pre_power"][0,j]-1
                    assert float(obj[col+"_lower"])-1.e-8<=rate<=float(obj[col+"_upper"])+1.e-8
            z["flipped"]=np.array([[float(stage[batch,seed,j]["original"])<0<=
                                    float(stage[batch,seed,j]["proposal"]) for j in range(n)]])
        else:
            z["flipped"]=np.zeros_like(actual)
        lost=prevok&~actual
        z["first_exit"]=lost&(lost.cumsum(0)==1)
        z["seen"]=prevok.cumsum(0)>0
        z["first_gain"]=~z["seen"]&actual
        z["time"]=np.broadcast_to(np.arange(1,h+1)[:,None],(h,n))
        z["j"]=np.broadcast_to(np.arange(n),(h,n))
        labels=([field["history"][q["graph_idx"]] for q in field["events"]]
                if field["events"] else field["history"])
        z["graph"]=np.broadcast_to(np.array(labels),(h,n))
        z["seed"]=np.full((h,n),seed)
        z["batch"]=np.full((h,n),batch)
        z["side"]=np.full((h,n),side)
        for key,v in z.items():
            data[key].append(v.ravel())
    return {k:np.concatenate(v) for k,v in data.items()}


def one_step(ref):
    z=same_records(ref)
    a,b,c=[z["side"]==s for s in ("D","N","event")]
    safe=z["pre_bad"]==0
    held=z["ref_bad"]==0
    lost=safe&~held
    first=z["first_exit"]
    before=~z["seen"]
    legacy=a&np.isin(z["batch"],["id_24","ood_42"])
    big=a&(z["batch"]=="300")
    refwin=held&(z["ref_power"]/z["pre_power"]<1-1.e-8)
    groups=dict(A=a,A_legacy=legacy,A_missed=legacy&~refwin,A_42=a&(z["batch"]=="42"),
                A_150=a&(z["batch"]=="150"),A_300=big,A_flip=big&z["flipped"],A_loose=a&(z["risk"]>.02),
                B=b,B_safe=b&safe,B_keep=b&safe&held,B_exit=b&lost,B_first=b&first,
                B_old=b&lost&(z["time"]<15),B_late=b&(z["time"]>=11),B_def=b&~safe,
                C=c,C_first=c&(z["time"]==1),C_urgent=c&before,C_recover=c&z["first_gain"],
                C_wait=c&before&~held,C_safe=c&safe,C_keep=c&safe&held,C_exit=c&lost,
                C_again=c&z["seen"]&~safe,C_late=c&safe&(z["time"]>=11))
    groups["B_loose"]=b&safe&(z["risk"]>.02)
    groups["C_loose"]=c&safe&(z["risk"]>.02)
    for key,n in dict(A=224,A_missed=35,A_flip=10,B=720,B_old=45,B_first=30,B_exit=48,
                      C=1440,C_first=96,C_recover=95,C_late=453).items():
        assert groups[key].sum()==n,(key,groups[key].sum())
    assert not (a&~safe).any()
    assert np.all(z["same"]>=0)
    core="side seed batch j graph time object move same alpha theta pre_margin ref_margin risk signal change explicit stem".split()
    variants=[(m,k) for m in ("raw","dose","equal") for k in (FIVE if m=="equal" else (*FIVE,"half","zero"))]
    for i in range(len(a)):
        info={k:z[k][i] for k in core}
        info.update({k:z[k][i] for k in ("pre_bad","ref_bad","pre_power","ref_power","ref_gap","first_exit","first_gain")})
        for m,k in variants:
            key=k+"_"+m
            for field in ("bad","power","gap","tv","victim"):
                info[key+"_"+field]=z[key+"_"+field][i]
        T["DECISIONS"].append(info)
    for label,mask in groups.items():
        for seed in ("both",0,1):
            sel=mask if seed=="both" else mask&(z["seed"]==seed)
            if not sel.any():
                continue
            info=dict(scene=label,seed=seed,n=sel.sum(),graphs=len(np.unique(z["graph"][sel])))
            count=lambda criteria:int((sel&criteria).sum())
            mean=lambda x:float(x[sel].mean())
            geometry=dict(**info,pre=count(safe),post=count(held),actual_win=count(refwin),
                          equal=100*mean(z["same"]),zeros=count(z["same"]<1.e-12),
                          movement=100*mean(z["move"]),alpha=mean(z["alpha"]),theta=mean(z["theta"]),
                          loose=count(z["risk"]>.02),no_signal=count(z["signal"]==0),
                          max_signal=float(z["signal"][sel].max()),shift=100*mean(z["change"]),
                          direct=100*mean(z["explicit"]),stem=100*mean(z["stem"]))
            for key in ("half","mix","soft","f"):
                miss=z[key+"_left"]
                geometry[key+"_left"]=float(np.median(miss[sel]))
                geometry[key+"_outside"]=count(miss>1.e-6)
                geometry[key+"_large"]=count(miss>.1)
                geometry[key+"_p90"]=float(np.quantile(miss[sel],.9))
            T["GEOMETRY"].append(geometry)
            for m,k in variants:
                key=k+"_"+m+"_"
                ok=z[key+"bad"]==0
                power=z[key+"power"]
                tv=z[key+"tv"]
                ratio=power/z["pre_power"]
                win=ok&(ratio<1-1.e-8)
                sample=ok&sel
                T["SAME"].append(dict(**info,mode=m,arm=k,ok=count(ok),win=count(win),
                    gain=count(ok&~held),lost=count(held&~ok),down=count(ratio<1.-1.e-8),
                    same_fail=count((z[key+"victim"]<0)&~held),
                    missed=mean(z[key+"bad"]),gap=mean(z[key+"gap"]),worst=z[key+"gap"][sel].max(),
                    tv=100*mean(tv),pct=100*np.expm1(mean(np.log(ratio))),
                    safe_pct=100*np.expm1(np.log(ratio[sample]).mean()) if sample.any() else None))
            if seed!="both":
                continue
            for mode in ("raw","dose","equal"):
                for k,q in [("mix","s"),("soft","mix"),("path","soft"),("path","f"),
                            ("path","s"),("path","half"),("path","zero"),("zero","soft")]:
                    if mode=="equal" and (q not in FIVE or k not in FIVE):
                        continue
                    x,y=k+"_"+mode+"_",q+"_"+mode+"_"
                    ox,oy=z[x+"bad"]==0,z[y+"bad"]==0
                    both=sel&ox&oy
                    p=z[x+"power"]/z[y+"power"]
                    T["PAIR"].append(dict(**info,mode=mode,arm=k,ref=q,protect=count(ox&~oy),
                         harm=count(oy&~ox),common=both.sum(),save=count(ox&oy&(p<1-1.e-8)),
                         log_pct=100*np.expm1(np.log(p[both]).mean()) if both.any() else None))
    # Restrict paired inference to entire held-out blocks, not selected failures.
    for label in ("A","A_legacy","A_300","B_safe","C_first","C_safe","C_urgent","B_loose","C_loose"):
        sel=groups[label]
        for k,q in [("path_dose","soft_dose"),("path_dose","path_raw"),("path_dose","half_dose"),
                    ("path_equal","soft_equal"),("f_dose","path_dose"),("soft_dose","mix_dose")]:
            for metric in ("ok","win"):
                def val(tag):
                    result=z[tag+"_bad"]==0
                    if metric=="win":
                        result&=z[tag+"_power"]<z["pre_power"]*(1-1.e-8)
                    return result[sel].astype(int)
                T["PAIRED"].append(paired(k,q,metric,z["graph"][sel],val(k),val(q),dict(scene=label)))


def export(folder):
    folder.mkdir(exist_ok=True)
    for name,records in T.items():
        with (folder/(STEM+"_"+name+".csv")).open("w",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=dict.fromkeys(k for r in records for k in r),lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--dest",default="report")
    parser.add_argument("--closed-only",action="store_true")
    args=parser.parse_args()
    ref=[reference(X15,"ratio10"+str(i)) for i in range(2)]
    summarize_closed(ref)
    for r in T["CLOSED"]:
        if r["seed"]=="both":
            print(r)
    if not args.closed_only:
        one_step(ref)
    export(BASE/args.dest)

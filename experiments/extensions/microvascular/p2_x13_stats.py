"""Reproduce the X13 tables from the signed X12 and X13 compact packets."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
STEM="GENFP_MICRO_MOTION_2026-12-15"
ARMS=("base","f_near","f_path","live","l_near","l_path")
SIDES=("N","D","event")
TIMES={"all":slice(None),"T1":slice(1),"T2-5":slice(1,5),"T6-15":slice(5,None)}
TABLE=defaultdict(list)
draws=np.random.default_rng(1214).multinomial(24,np.full(24,1/24),5000)


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pack(root,key):
    with np.load(root/(key+".npz")) as z:
        blocks=defaultdict(dict)
        for k in z:
            tag,field=k.split("/")
            blocks[tag][field]=z[k]
    return blocks


def verify(prev,run):
    path=prev/"release"
    seal=read(path/"complete.json")
    book=read(run/"account/complete.json")
    checks=read(run/"checks/complete.json")
    floor=read(run/"floor/complete.json")
    lock=checks["lock"]
    assert lock["parent"]==book["stamp"] and floor["checks"]==sha(run/"checks/complete.json")
    assert book["stamp"]["seal"]==sha(path/"complete.json")
    assert book["stamp"]["spec"]==sha(run/(STEM+".md"))
    assert book["stamp"]["parent"]==sha(prev/"p2_x12_model.py")
    for name,rec in [("account",book["stamp"]),("replay",lock),("floor",floor)]:
        file="p2_x13_"+name+".py"
        assert sha(run/file)==sha(HERE/file)==rec["source"]
    allkeys={arm+str(seed) for arm in ARMS for seed in (0,1)}
    assert all(set(x["jobs"])==allkeys for x in (book,seal,checks,floor))
    ref=read(path/"base0.json")["fields"]
    data={}
    for key in sorted(allkeys):
        for folder,receipt,field in [(path,seal,"compact"),(run/"account",book,"hash"),
                                    (run/"checks",checks,"hash")]:
            stamp=folder/(key+".json")
            assert sha(stamp)==receipt["jobs"][key]
            assert sha(stamp.with_suffix(".npz"))==read(stamp)[field]
        assert sha(run/"floor"/(key+".npz"))==floor["jobs"][key]["hash"]
        old=read(path/(key+".json"))
        report=read(run/"checks"/(key+".json"))
        assert report["weight"]==old["state"] and report["lock"]==lock
        assert sum(bool(t["full"]) for t in report["runs"])==floor["jobs"][key]["probes"]
        for row in report["runs"]:
            c=row["cost"]
            assert c["equilibria"]==c.get("all_systems",0) and not c["adjoints"]
            TABLE["COST"].append(dict(key=key,tag=row["tag"],n=row["n"],
                solves=c["equilibria"],peak_mass=c["peak_mass"],seconds=row["elapsed"],
                replay_error=row["motion"],raw_sha=row["full"]))
        saved=pack(path,key)
        bookvals=pack(run/"account",key)
        for tag,row in bookvals.items():
            assert all(ref[tag][a]==old["fields"][tag][a] for a in ("history","events"))
            refvals=saved[tag]
            for v,k in [("M","moves"),("B","B"),("theta","theta"),("R","dist")]:
                np.testing.assert_allclose(row[v],refvals[k],rtol=0,atol=3.e-12)
            np.testing.assert_allclose(row["M"]-row["branch"],refvals["ordinary"],rtol=0,atol=3.e-12)
            np.testing.assert_allclose(row["net"][-1],refvals["net"],rtol=0,atol=3.e-12)
            assert row["closure"].max()<3.e-12
            ok=refvals["ok"]
            row["lost"]=ok[:-1]&~ok[1:]
            row["first"]=first(row["lost"])
            row["served"]=ok[1:]
        replay=pack(run/"checks",key)
        lower=pack(run/"floor",key)
        for tag,j in lower.items():
            target=bookvals[tag.replace("own_","300_")] if tag.startswith("own_") else replay[tag]
            assert np.all(j["free"]<=j["fixed"]+1.e-12) and np.all(j["fixed"]<=target["M"]+1.e-12)
            target.update(j)
        data[key]=(bookvals,replay,saved)
    for key,(_,replay,saved) in data.items():
        for tag,r in replay.items():
            side=tag.split("_")[1]
            src=key if tag.startswith("own_") else "base"+key[-1]
            old=data[src][2]["300_"+side]
            for part,sl in [("pre",slice(None,-1)),("ref",slice(1,None))]:
                np.testing.assert_array_equal(r[part+"_good"],old["ok"][sl])
                np.testing.assert_allclose(r[part+"_power"],old["power_t"][sl],rtol=2.e-12)
            if "matched_tv" in r:
                np.testing.assert_allclose(r["matched_e_tv"],r["matched_tv"],rtol=0,atol=3.e-12)
            if tag.startswith("own_") or key.startswith("base"):
                np.testing.assert_allclose(r["actual_tv"],old["moves"],rtol=0,atol=3.e-12)
    p={s:np.array([evt["graph_idx"] for evt in ref["300_event"]["events"]]) if s=="event"
       else np.arange(24) for s in SIDES}
    return data,p


def first(mask):
    return mask&(mask.cumsum(0)==1)


def merge(data,arm,seed,i,tag):
    values=[data[arm+str(s)][i][tag] for s in ((0,1) if seed=="both" else (seed,))]
    return {k:np.concatenate([v[k] for v in values],axis=1) for k in values[0]}


def ci(pid,num,den):
    a=draws@np.bincount(pid,weights=num,minlength=24)
    b=draws@np.bincount(pid,weights=den,minlength=24)
    return np.quantile(a[b>0]/b[b>0],[.025,.975]) if (b>0).any() else [np.nan,np.nan]


def credit(row,pid,field,v):
    row[field]=v.mean()
    if pid is not None and row["seed"]=="both" and row["time"]=="all":
        row[field+"_lo"],row[field+"_hi"]=ci(pid,v,np.ones_like(v))


def movement(a,b,idata,pid):
    for label,sl in TIMES.items():
        def total(v):
            return 100*v[sl].sum(0)
        row=dict(**idata,time=label,n=a["M"].shape[1],theta=a["theta"][sl].mean())
        for k in ("A","B","paid","M","K","branch","R","F"):
            row[k]=total(a[k]).mean()
        d=dict(basic=a["A"]-b["A"],span=(a["B"]-b["B"])*(a["theta"]+b["theta"])/2,
               dose=(a["theta"]-b["theta"])*(a["B"]+b["B"])/2,cancel=b["K"]-a["K"],
               coord=a["branch"]-b["branch"])
        np.testing.assert_allclose(sum(d.values()),a["M"]-b["M"],atol=2.e-12,rtol=0)
        row["offset_pct"]=100*row["K"]/(row["paid"]+row["A"])
        d["diff"]=a["M"]-b["M"]
        for k,v in d.items():
            credit(row,pid,k,total(v))
        if "lost" in a:
            row.update(first_exit=a["first"][sl].sum(),exits=a["lost"][sl].sum(),
                       net_at_end=100*a["net"][sl][-1].mean(),served=a["served"][sl][-1].sum())
        TABLE["MOTION"].append(row)
        if "free" in a:
            out=dict(**idata,time=label,n=row["n"],M=row["M"],ref=total(b["M"]).mean())
            for t in ("fixed","free"):
                credit(out,pid,t,total(a[t]))
                credit(out,pid,t+"_diff",total(a[t]-b["M"]))
                out[t+"_above_steps"]=(a[t][sl]>b["M"][sl]+1.e-12).sum()
                out[t+"_above_paths"]=(total(a[t]-b["M"])>1.e-10).sum()
            TABLE["FLOOR"].append(out)


def crossing(a,b,own,meta,pid):
    for label,sl in TIMES.items():
        def total(v):
            return 100*v[sl].sum(0)
        out=dict(**meta,time=label)
        for k in ("A","B","M"):
            for suffix,v in [("state",a[k]-b[k]),("history",own[k]-a[k])]:
                credit(out,pid,k+"_"+suffix,total(v))
            if k!="M":
                np.testing.assert_allclose(a[k+"00"],b[k],atol=3.e-12,rtol=0)
                hid=(a[k+"10"]-a[k+"00"]+a[k]-a[k+"01"])/2
                credit(out,pid,k+"_hidden",total(hid))
                credit(out,pid,k+"_read",total(a[k]-b[k]-hid))
        TABLE["CROSS"].append(out)

def compare(v,x,y,meta,pid,times=TIMES):
    for label,sl in times.items():
        pre=v["pre_good"][sl]
        gx,gy=v[x+"_good"][sl],v[y+"_good"][sl]
        joint=gx&gy
        row=dict(**meta,time=label,action=x,ref=y,n=pre.size,zero=(v[x+"_tv"][sl]<1.e-12).sum(),
                 safe=pre.sum(),fail=(pre&~gx).sum(),ref_fail=(pre&~gy).sum(),
                 protected=(pre&gx&~gy).sum(),induced=(pre&~gx&gy).sum(),
                 recover=(~pre&gx).sum(),ref_recover=(~pre&gy).sum(),
                 gain=(~pre&gx&~gy).sum(),drop=(~pre&~gx&gy).sum(),
                 missed=v[x+"_missed"][sl].sum(),worst=v[x+"_gap"][sl].max(),
                 mean_gap=v[x+"_gap"][sl].mean(),common=joint.sum(),
                 tv=100*v[x+"_tv"][sl].sum(0).mean())
        if x+"_distance" in v:
            row["to_actual"]=100*v[x+"_distance"][sl].sum(0).mean()
        log=100*np.log(v[x+"_power"][sl]/v[y+"_power"][sl])
        row["log_pct"]=np.mean(log[joint]) if joint.any() else np.nan
        if meta["seed"]=="both" and label=="all":
            for k,m,c in [("net_protect",(gx*1.-gy)*pre*100,pre),
                          ("net_recover",(gx*1.-gy)*~pre*100,~pre),("power",log*joint,joint)]:
                row[k+"_lo"],row[k+"_hi"]=ci(pid,m.sum(0),c.sum(0))
        TABLE["TRIAL"].append(row)


def intensity(v,ref,meta,pid):
    actions=("ref","actual","matched","matched_e")
    for time,sl in TIMES.items():
        safe=v["pre_good"][sl]
        y=v["actual_good"][sl]
        m=v["matched_good"][sl]
        r=v["ref_good"][sl]
        both=v["matched_e_good"][sl]&m&safe
        common=both&y&r
        row=dict(**meta,time=time,n=m.size,up=(v["actual_tv"][sl]>ref["M"][sl]+1.e-12).sum(),
                 pre=safe.sum(),rescued=(safe&~y&m).sum(),lost=(safe&y&~m).sum(),
                 change=(safe&~y&r&m).sum(),remain=(safe&~y&r&~m).sum(),common=common.sum(),
                 matched_both=both.sum())
        for mode in ("fixed","free"):
            outside=v[mode][sl]>v["common_move"][sl]+1.e-12
            row[mode+"_rescued_outside"]=(safe&~y&m&outside).sum()
            row[mode+"_extra_outside"]=(safe&~y&r&m&outside).sum()
            if time=="all" and meta["seed"]=="both":
                idx=safe&~y&m
                row[mode+"_out_lo"],row[mode+"_out_hi"]=ci(pid,(idx&outside).sum(0)*100,idx.sum(0))
        if time=="all" and meta["seed"]!="both" and meta["arm"] in ("live","l_near","l_path"):
            for t,i in np.ndindex(m.shape):
                TABLE["PAIRED"].append(dict(**meta,action=t+1,graph=i,
                    arm_tv=v["M"][t,i],ref_tv=ref["M"][t,i],
                    **{k:v[k][t,i] for k in ("pre_good","ref_good","actual_good","matched_good",
                        "common_move","fixed","free","pre_power","actual_power","matched_power",
                        "ref_power","pre_gap","actual_gap","matched_gap","ref_gap")}))
        for a in actions:
            log=100*np.log(v[a+"_power"][sl]/v["pre_power"][sl])
            row[a]=log[common].mean() if common.any() else np.nan
        log=100*np.log(v["matched_power"][sl]/v["matched_e_power"][sl])
        row["vs_matched"]=log[both].mean() if both.any() else np.nan
        if time=="all" and meta["seed"]=="both":
            row["vs_lo"],row["vs_hi"]=ci(pid,(log*both).sum(0),both.sum(0))
            row["save_lo"],row["save_hi"]=ci(pid,((m*1.-y)*safe*100).sum(0),safe.sum(0))
        TABLE["INTENSITY"].append(row)


def endpoints(z,meta):
    s,f,p=z["s_obj"],z["f_obj"],z["pre_obj"]
    next_ok=z["ref_good"]
    desc=first(z["ref_margin"]<z["pre_margin"]-1.e-10)
    lost=first(z["pre_good"]&~next_ok)
    masks=dict(T1=np.broadcast_to(np.arange(15)[:,None]==0,s.shape),first_drop=desc,
               first_exit=lost,all_exits=z["pre_good"]&~next_ok)
    both=(s<0)&(f<0)
    pred=(z["forecast_s"]>=z["threshold"])&(z["forecast_f"]>=z["threshold"])
    for k,sel in masks.items():
        def count(m):
            return int((sel&m).sum())
        TABLE["ENDS"].append(dict(**meta,cut=k,n=sel.sum(),both_down=count((s<p-1.e-10)&(f<p-1.e-10)),
            s_down=count(s<p-1.e-10),f_down=count(f<p-1.e-10),same_both_fail=count(both),
            any_common_victim=count(z["s_f_same_victim"]>0),
            s_pass=count(z["s_good"]),f_pass=count(z["f_good"]),
            neither_pass=count(~z["s_good"]&~z["f_good"]),both_pass=count(z["s_good"]&z["f_good"]),
            both_pred_ok=count(pred),false_both=count(both&pred),both_pred_bad=count(
                (z["forecast_s"]<z["threshold"])&(z["forecast_f"]<z["threshold"])),
            actual_pass=count(z["actual_good"])))
        if meta["seed"]!="both":
            for t,i in zip(*np.where(sel)):
                TABLE["OBJECTS"].append(dict(**meta,cut=k,action=t+1,graph=i,
                    **{j:z[j][t,i] for j in ("object","pre_margin","ref_margin","pre_obj",
                        "s_obj","f_obj","actual_obj","threshold","forecast_s","forecast_f",
                        "s_good","f_good","actual_good","pre_good","ref_good")}))
    if meta["seed"]=="both" and meta["history"]=="own":
        assert np.all(z["ref_good"]==z["actual_good"])


def summary(data,p):
    for seed in ("both",0,1):
        for arm in ARMS:
            for side in SIDES:
                meta=dict(arm=arm,seed=seed,side=side)
                pid=np.tile(p[side],2 if seed=="both" else 1)
                for size in ("id_24","ood_42","42","150","300"):
                    tag=size+"_"+side
                    own=merge(data,arm,seed,0,tag)
                    old=merge(data,"base",seed,0,tag)
                    movement(own,old,dict(**meta,history="own",size=size),pid if size=="300" else None)
                v=merge(data,arm,seed,1,"E_"+side)
                b=merge(data,"base",seed,1,"E_"+side)
                common=dict(**meta,history="E")
                movement(v,b,dict(**common,size="300"),pid)
                crossing(v,b,own,common,pid)
                compare(v,"actual","ref",common,pid)
                if side=="N":
                    endpoints(v,common)
                    intensity(v,b,common,pid)
                    for x,y in [("matched","matched_e"),("matched","actual"),("matched_e","ref")]:
                        compare(v,x,y,common,pid)
                if arm=="live" and side!="N":
                    continue
                self_v=v if arm=="base" else merge(data,arm,seed,1,"own_"+side)
                if side=="N":
                    endpoints(self_v,dict(**meta,history="own"))
                if arm not in ("base","live"):
                    for h,history in [(v,"E"),(self_v,"own")]:
                        for x,y in [("actual","off"),("zero","off"),("contrast","off"),
                                    ("actual","zero"),("contrast","actual")]:
                            compare(h,x,y,dict(**meta,history=history),pid)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--root",type=Path,default=Path("archive/micro_motion_20261215"))
    a.add_argument("--prev",type=Path,default=Path("archive/micro_dual_path_20261215"))
    a.add_argument("--dest",default="report")
    args=a.parse_args()
    folder=args.root/args.dest
    folder.mkdir(exist_ok=True)
    summary(*verify(args.prev,args.root))
    for name,rows in TABLE.items():
        path=folder/(STEM+"_"+name+".csv")
        with path.open("w",newline="",encoding="utf8") as out:
            cols=dict.fromkeys(k for r in rows for k in r)
            writer=csv.DictWriter(out,fieldnames=cols,lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(name,len(rows),sha(path)[:16])

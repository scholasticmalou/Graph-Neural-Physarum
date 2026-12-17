"""Audit frozen P2-X mechanisms, cluster paired observations by topology, and publish."""
import csv
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import shutil
import numpy as np
from p2_results import ROOT,DEST,TEST,STATIC,EVENTS,read,sha,compare,pct,med,TOL
from p2_x_stats import GATE,OPS,POLS

ANALYSIS=ROOT/"analysis"
PREFIX="GENFP_MICRO_EXCHANGE_2026-12-15"


def rows(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def write(k,vals):
    keys=list(dict.fromkeys(k for r in vals for k in r))
    with (DEST/(PREFIX+"_"+k+".csv")).open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,keys)
        w.writeheader()
        w.writerows(vals)


@lru_cache(None)
def resample(n):
    return np.random.default_rng(1214).multinomial(n,np.full(n,1/n),size=5000)


def interval(y,idx,log=False):
    n=int(idx.max())+1
    cols=np.bincount(idx,weights=y)
    count=np.bincount(idx)
    w=resample(n)
    v=(w@cols)/(w@count)
    if log:
        v=np.expm1(v)
    return (100*np.quantile(v,[.025,.975])).tolist()


def effect(a,b):
    return int((a&~b).sum()),int((b&~a).sum())


def paired_steps(values,meta):
    nums={k:np.asarray([float(a[k]) for a in values]) for k in values[0]
          if k not in ("policy","seed","split","side","graph","index")}
    names,idx=np.unique([r["graph"] for r in values],return_inverse=True)
    n=len(values)
    def ok(k):
        return nums[k+"_gap"]<=TOL
    def target(k):
        return nums[k+"_hit_ok"].astype(bool)
    def number(k):
        return int(nums[k].sum())
    labels=("f","s","h","r","a","b","fsf","fss","rhr","rhh","aha","ahh")
    r=dict(**meta,n=n,graphs=len(names),target_hit=number("hit"),local_hit=number("local_hit"),
       dose=float(nums["exchange"].mean()),cheap_q_res=float(nums["r_res"].max()),
       full_q_res=float(nums["a_res"].max()))
    for k in labels:
        r[k+"_served"]=int(ok(k).sum())
        r[k+"_move"]=float(nums[k+"_move"].mean())
        r[k+"_target"]=int(target(k).sum())
        r[k+"_new"]=number(k+"_any_new")
        r[k+"_power"]=pct(nums[k+"_p"][ok(k)]/nums["p0"][ok(k)])
    for name,a,b in (("fs","f","s"),("fs_tv","fsf","fss"),("fh","f","h"),("hr","h","r"),("ha","h","a"),
                     ("hr_tv","rhh","rhr"),("ha_tv","ahh","aha"),("ba","b","a"),("ra","r","a")):
        lost,won=effect(ok(a),ok(b))
        lo,hi=interval(ok(b).astype(float)-ok(a),idx)
        common=ok(a)&ok(b)
        v=nums[b+"_p"][common]/nums[a+"_p"][common]
        r.update({name+"_"+k:val for k,val in
               dict(gain=won,loss=lost,delta=100*(won-lost)/n,lo=lo,hi=hi,common=int(common.sum()),power=pct(v)).items()})
    for label in ("sparse","local"):
        for state in ("f","s"):
            flag=nums[label+("_s_harm" if state=="s" else "_harm")].astype(bool)
            harmed=~ok(state)
            r.update({label+"_"+state+"_"+k:int(v.sum()) for k,v in
                        dict(tp=flag&harmed,fp=flag&~harmed,fn=~flag&harmed,tn=~flag&~harmed).items()})
    for a in ("r","a"):
        better=nums[a+"_target"]>nums["h_target"]+1.e-10
        moved=~target("h")&target(a)
        new=nums[a+"_new_other"].astype(bool)
        r.update({a+"_"+k:int(v.sum()) for k,v in
             dict(improves_target=better,rescued=moved,rescue_all=moved&ok(a),
                  rescued_new=moved&new,rescued_unresolved=moved&~ok(a)&~new,
                  new_other=new,already_ok_lost=ok("h")&~ok(a),target_only=target(a)&~ok(a)).items()})
        assert r[a+"_rescued"]==sum(r[a+"_"+k] for k in ("rescue_all","rescued_new","rescued_unresolved"))
    diff=nums["target_flow"]-nums["target_flow_s"]
    np.testing.assert_allclose(diff,nums["direct_flow"]+nums["network_flow"],atol=1.e-9)
    r["network_reversal"]=int((diff*nums["direct_flow"]<-1.e-15).sum())
    r["network_dominant"]=int((abs(nums["network_flow"])>abs(nums["direct_flow"])).sum())
    r["a_positive"]=int((nums["a_gain"]>1.e-10).sum())
    r["a_over_b"]=int((nums["a_target"]>nums["b_target"]+1.e-10).sum())
    r["r_zero_spatial"]=int((nums["r_directed"]<=1.e-12).sum())
    return r


def mechanism():
    table=rows(ANALYSIS/"same.csv")
    assert len(table)==11940
    groups=defaultdict(list)
    for v in table:
        ev=v["split"] in EVENTS
        ok=bool(float(v["ok"]))
        group="event" if ev else v["side"]
        stages=[(group,"all"),(group,"served" if ok else "broken")]
        if v["t"]=="0":
            stages.append((group,"first"))
        if ev:
            for mark in ("acute","fresh","relapse"):
                if int(v[mark]):
                    stages.append((group,mark))
        elif v["side"] in "DN" and int(v["late"]):
            stages.extend([(group,"late"),("DN","late")])
        if ok and float(v["f_gap"])>TOL:
            stages.append((group,"lost"))
        for grp,phase in stages:
            for s in ("all",v["seed"]):
                groups[v["policy"],grp,phase,s].append(v)
    record=[paired_steps(v,dict(policy=pol,group=tag,phase=phase,seed=s)) for (pol,tag,phase,s),v in groups.items()]
    write("STATES",record)
    by={"/".join(str(v[k]) for k in ("policy","group","phase","seed")):v for v in record}
    parent=read(GATE/"seal/results.json")["mechanism"]
    for pol in POLS:
        for phase in ("acute","fresh","relapse","late"):
            sub=by[f"{pol}/"+("DN" if phase=="late" else "event")+f"/{phase}/all"]
            old=parent[f"{pol}/{phase}/all"]
            assert (sub["n"],sub["f_served"],sub["s_served"])==(old["n"],old["served"],old["off"]["served"])
    return by


def cast(row):
    strings={"policy","graph","arm","states","split","side"}
    floats={"p0","p1","power","gap","gap0","area","net","move","obj","best_power","best_obj","cos","tv",
            "anchor_tv","D_D","N_N","D_N","N_D","gap_D_N","gap_N_D","product_min"}
    return {k:(v if k in strings else None if v=="" else float(v) if k in floats else int(v))
            for k,v in row.items()}


def key(r):
    return r["graph"],r["index"],r["seed"]


def baselines():
    # Synthetic-only historical table from the previous gate receipt.
    old=read(GATE/"seal/results.json")
    tab=rows(ANALYSIS/"paths.csv")
    pr=rows(ANALYSIS/"pairs.csv")
    for filename in ("paths.csv","pairs.csv"):
        assert sha(GATE/"seal"/filename)==old["files"][filename]
    paths=[cast(v) for v in tab]
    pairs=[cast(v) for v in pr]
    prior_paths=[cast(v) for v in rows(GATE/"seal"/"paths.csv")]
    prior_pairs=[cast(v) for v in rows(GATE/"seal"/"pairs.csv")]
    assert all(v["split"] in (*STATIC,*EVENTS,"val_20") for v in prior_paths)
    result={}
    for pol in POLS:
        for tag,parts,side,ref in (("pair",TEST,"pair","joint"),("D",TEST,"D","joint"),("N",TEST,"N","joint"),
                                  ("M",TEST,"M","joint"),("events",EVENTS,"D","damage")):
            pop=pairs if side=="pair" else paths
            subset=lambda r:r["split"] in parts and (side=="pair" or r["side"]==side)
            all_old=prior_pairs if side=="pair" else prior_paths
            def group(arm):
                src=pop if arm in OPS else all_old
                return [v for v in src if subset(v) and (src is all_old or v["policy"]==pol) and v["arm"]==arm]
            for arm in ("f","s","h","r","a"):
                x=group(arm)
                if arm=="f":
                    oldmap={key(v):v for v in group(pol)}
                    for r in x:
                        assert all(r[k]==oldmap[key(r)][k] for k in r if k not in ("policy","arm","bothheld"))
                for name in ([ref,"s"] if side=="pair" else [ref,"unit","s"]):
                    y=group(name)
                    a=compare(y,x,side=="pair")
                    if side!="pair":
                        oldmap={key(v):v for v in y}
                        for flag in ("ok","held"):
                            z=[(oldmap[key(v) if name!="unit" else (*key(v)[:2],-1)],v) for v in x]
                            z=[(l,r) for l,r in z if l[flag] and r[flag]]
                            a[flag+"_depth"]=dict(n=len(z),left=pct([l["power"]/l["p0"] for l,r in z]),
                                                right=pct([r["power"]/r["p0"] for l,r in z]))
                    result[f"{pol}/{tag}/{name}_{arm}"]=a
    return result


def independent(data):
    paths=rows(ANALYSIS/"paths.csv")
    pairs=rows(ANALYSIS/"pairs.csv")
    steps=rows(ANALYSIS/"steps.csv")
    strata=defaultdict(list)
    for v in steps:
        strata[v["policy"],v["arm"],v["split"],v["graph"],v["index"],v["seed"],v["side"]].append(v)
    assert len(strata)==len(paths)==5420
    flags={}
    for row in paths:
        k=row["policy"],row["arm"],row["split"],row["graph"],row["index"],row["seed"],row["side"]
        trajectory=strata[k]
        assert [int(v["t"]) for v in trajectory]==list(range(16))
        bits="".join(str(int(float(v["gap"])<=TOL)) for v in trajectory)
        assert bits==row["states"] and bits[-1]==row["ok"]
        assert int(row["held"])==int("1" in bits and not "10" in bits)
        flags[k]=[b=="1" and float(v["power"])/float(row["p0"])<1.-1.e-8 for b,v in zip(bits,trajectory)]
    for row in pairs:
        k=row["policy"],row["arm"],row["split"],row["graph"],row["index"],row["seed"]
        for t in (1,15):
            assert all(flags[k+(side,)][t] for side in "DN")==bool(int(row["own"+str(t)]))
    # Rebuild curves with independent first/last logic and track delay, conditional on ever reaching.
    details={}
    for pol in POLS:
        for op in OPS:
            ref=f"{pol}/events/D/{op}/all"
            ev=[v for v in paths if v["policy"]==pol and v["arm"]==op and v["split"] in EVENTS]
            early=[v for v in ev if v["states"].find("1") in range(1,6)]
            late=[v for v in ev if v["states"].find("1")>=6]
            lost=[v for v in ev if "10" in v["states"]]
            lags=[r["states"].index("10")+1-r["states"].index("1") for r in lost]
            assert len(early)+len(late)==data["scores"][ref]["ever"]
            assert len(lost)==data["scores"][ref]["ever"]-data["scores"][ref]["held"]
            p=[v for v in paths if v["policy"]==pol and v["arm"]==op and v["split"] in TEST]
            d=[v for v in p if v["side"]=="D"]
            n=[v for v in p if v["side"]=="N"]
            details[f"{pol}/{op}"]=dict(event_relapsed=len(lags),relapse_lag=med(lags),early=len(early),late=len(late),
                early_held=sum(int(v["held"]) for v in early),event_relapse_unresolved=sum(v["ok"]=="0" for v in lost),
                first_d=sum(int(v["win1"]) for v in d),first_n=sum(int(v["win1"]) for v in n),
                first_d_served=sum(int(v["t1"]) for v in d),first_n_served=sum(int(v["t1"]) for v in n))
    return details


def fixed_time():
    table=rows(ANALYSIS/"paths.csv")
    result={}
    for pol in POLS:
        by={op:{key(v):v["states"] for v in table if v["policy"]==pol and v["arm"]==op and v["split"] in EVENTS}
            for op in OPS}
        for k in (5,10):
            for left,right in (("f","h"),("h","r"),("h","a"),("r","a"),("s","r")):
                common=[z for z,s in by[left].items() if s[k]==by[right][z][k]=="1"]
                row=dict(n=len(common))
                for op in (left,right):
                    row[op]=sum("0" not in by[op][z][k:] for z in common)
                result[f"{pol}/{k}/{left}{right}"]=row
    return result


if __name__=="__main__":
    data=read(ANALYSIS/"closed.json")
    assert data["script"]==sha(Path(__file__).with_name("p2_x_stats.py"))
    for file,h in data["files"].items():
        assert sha(ANALYSIS/file)==h
    closed=independent(data)
    evidence=mechanism()
    reference=baselines()
    result=dict(phase=evidence,reference=reference,events=closed,fixed=fixed_time(),
                source=sha(Path(__file__)),summary=sha(ANALYSIS/"closed.json"))
    with (DEST/(PREFIX+"_CHECK.json")).open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False,indent=1)
    shutil.copyfile(ANALYSIS/"closed.json",DEST/(PREFIX+".json"))
    for field in ("paths","pairs","costs","scores","curves"):
        shutil.copyfile(ANALYSIS/(field+".csv"),DEST/(PREFIX+"_"+field.upper()+".csv"))
    print("VERIFIED",len(evidence),len(reference))
    for k in ("event/acute","event/fresh","event/relapse","event/served","DN/late"):
        r=evidence["damage_gated/"+k+"/all"]
        print(k,r["n"],*[r[a+"_served"] for a in ("f","s","fsf","fss","h","r","a","b","rhh","rhr","ahh","aha")])

"""Frozen P2 ablations, paired transfer statistics and reproducible budgets. NumPy only."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT=Path(sys.argv[1]).resolve()
DEST=Path(sys.argv[2]).resolve()
DEST.mkdir(exist_ok=True)
TOL=1e-6
NAMES=["O","legacy","anchor","absolute","repeat","joint","contrast","damage","damage_cond",
       "contrast_off","damage_cond_off","unit"]
REAL=["absolute","joint","contrast","damage","damage_cond"]
STATIC=("id_24","ood_42","equal_pressure_24")
EVENTS=("event_id_24","event_ood_42")
TEST=STATIC[:2]
DS=(("legacy","anchor"),("anchor","absolute"),("absolute","repeat"),("repeat","joint"),
    ("joint","contrast"),("joint","damage"),("damage","damage_cond"),("contrast","damage_cond"),
    ("contrast_off","contrast"),("damage_cond_off","damage_cond"),
    ("O","contrast"),("O","damage_cond"),("unit","contrast"),("unit","damage_cond"),
    ("unit","joint"),("unit","damage"),("O","joint"),("O","damage"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def table(name,rows):
    with (DEST/name).open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def pct(v):
    return float(np.expm1(np.log(v).mean())*100) if len(v) else None


def med(v):
    a=[z for z in v if z is not None and math.isfinite(z)]
    return float(np.median(a)) if a else None


def verify_training():
    out={}
    plans={}
    rows=[]
    for step in "ABC":
        seal=read(ROOT/f"seal_{step}.json")
        for f,h in seal["gate"].items():
            assert sha(ROOT/f)==h
        for name,config in seal["runs"].items():
            folder=ROOT/name
            assert config==read(folder/"done.json")
            assert config["weights"]==sha(folder/"e24.pt")
            assert config["history"]==sha(folder/"history.json")
            hist=read(folder/"history.json")
            assert len(hist)==192 and config["solves"]==24576
            s=config["seed"]
            assert config["shared_start"]==read(ROOT/"gate_cpu.json")["starts"][s]
            order=[(v["step"],v["ids"],v["lr"]) for v in hist]
            pair=(s,step=="A")
            assert plans.setdefault(pair,order)==order
            if step!="A":
                assert all(sorted(j for _,ids,_ in order[k:k+16] for j in ids)==list(range(64))
                           for k in range(0,192,16))
            assert sum(v["damaged"] for v in hist)==config["damaged"]
            for item in hist:
                if item["diag"] is None:
                    continue
                for part,detail in item["diag"].items():
                    rows.append(dict(arm=config["arm"],seed=s,epoch=1+item["step"]//8,
                         step=item["step"],part=part,**{k:detail.get(k) for k in
                         ("d","n","mean","diff","cos","retain","branch")}))
            out[name]=dict(weights=config["weights"],delta=config["delta_norm"],
                           seconds=config["seconds"],damaged=config["damaged"])
    for s in (0,1):
        for a,b in (("damage","damage_cond"),("joint","contrast")):
            x,y=[read(ROOT/(z+str(s))/"history.json") for z in (a,b)]
            assert [v["event"] for v in x]==[v["event"] for v in y]
            assert x[0]["loss"]==y[0]["loss"]
    table("train_grad.csv",rows)
    diag={}
    for arm in ("repeat","joint","contrast","damage","damage_cond"):
        for ep in (1,2,12,24):
            for part in ("eff","gap"):
                z=[v for v in rows if v["arm"]==arm and v["epoch"]==ep and v["part"]==part]
                assert len(z)==16
                scale=sum((t["d"]**2+t["n"]**2)*.5 for t in z)
                def ratio(k):
                    if not scale or not all(t[k] is not None for t in z):
                        return None
                    return math.sqrt(sum(t[k]**2 for t in z)/scale)
                diag[f"{arm}/{ep}/{part}"]=dict(cos=med([v["cos"] for v in z]),
                    opposing=sum(v["cos"] is not None and v["cos"]<0 for v in z),
                    active=sum(v["cos"] is not None for v in z),scale=(scale/len(z))**.5,
                    shared=ratio("mean"),difference=ratio("diff"),branch=ratio("branch"))
    return dict(runs=out,gradients=diag)


def row(key,raw,steps):
    p,obj,gap,unmet,new,moves=(np.asarray(raw[k]) for k in
            ("power_t","obj_t","gap_t","unmet_t","new_t","moves"))
    if len(new)==15:  # Historical rows start new-user counts at T1.
        new=np.r_[0,new]
    assert len(new)==16 and new[0]==0
    assert len(p)==len(gap)==len(obj)==16 and len(moves)==15
    good=gap<=TOL
    assert np.array_equal(good,unmet==0) and good[-1]==raw["ok"]
    low=p/p[0]<1-1e-8
    success=good&low
    first=int(good.argmax()) if good.any() else -1
    best=int(np.where(good,obj,np.inf).argmin()) if good.any() else -1
    held=first>=0 and bool(good[first:].all())
    for t in range(16):
        steps.append(dict(**key,t=t,ok=int(good[t]),power=p[t],objective=obj[t],
                     gap=gap[t],unmet=unmet[t],new=new[t],move=moves[t-1] if t else 0))
    return dict(**key,targets=int(raw["targets"]),t1=int(good[1]),t5=int(good[5]),
            t10=int(good[10]),ok=int(good[-1]),first=first,held=int(held),ever=int(first>=0),
            returned=int(not held and good[-1]),lost=int((new[1:]>0).any()),
            win1=int(success[1]),win=int(success[-1]),p0=p[0],p1=p[1],power=p[-1],
            obj=obj[-1],best_t=best,best_power=p[best] if best>=0 else None,
            best_obj=obj[best] if best>=0 else None,
            gap0=gap[0],gap=gap[-1],area=gap[1:].sum(),unmet=int(unmet[-1]),
            move=moves.sum(),net=raw["net"],states="".join(map(str,good.astype(int))))


def extract(z,head,j):
    prefix=head+"_" if head!="real" else ""
    get=lambda k:z[prefix+k]
    def column(k):
        return get(k)[:,j]
    gaps=column("cap_deficit")
    x=column("x")
    assert np.isfinite(gaps).all() and np.isfinite(x).all()
    np.testing.assert_allclose(x.sum(1),1.,rtol=0,atol=1e-10)
    failed=gaps>TOL
    p=column("power")
    assert (p>0).all()
    return dict(power_t=p,obj_t=column("obj"),gap_t=gaps.max(1),unmet_t=failed.sum(1),
                new_t=(failed&~failed[:1]).sum(1),moves=abs(np.diff(x,axis=0)).sum(1)*.5,
                ok=not failed[-1].any(),targets=get("tgt")[j].sum(),net=float(abs(x[-1]-x[0]).sum()*.5))


def key_for(split,side,arm,seed,j,key):
    return dict(split=split,side=side,arm=arm,seed=seed,index=j,graph=key)


def collect():
    synth=read(ROOT/"synthetic.json")
    real=read(ROOT/"anatomy.json")
    assert sha(ROOT/"synthetic.json")==read(ROOT/"verified.json")["source"]
    assert sha(ROOT/"anatomy.json")==read(ROOT/"real_verified.json")["source"]
    assert sha(ROOT/"unit.json")==synth["unit"]
    unit=read(ROOT/"unit.json")
    steps,rows,pairs,clock=[],[],[],[]
    shape=[]
    for file,h in synth["files"].items():
        path=ROOT/"scores"/file
        assert sha(path)==h
        with np.load(path) as inp:
            z=dict(inp)
        meta=json.loads(str(z["meta"]))
        assert meta["signature"]==synth["signature"]
        name,arm,s=meta["split"],meta["label"],meta["seed"]
        sides=[k for k in ("D","N","M") if k in meta]
        for side in sides:
            rec=meta[side]
            clock.append(dict(arm=arm,seed=s,split=name,side=side,seconds=rec["seconds"],
                              systems=rec["calls"]["systems"],cross=meta.get("cross",{}).get("systems",0) if side=="D" else 0))
        for j,key in enumerate(meta["keys"]):
            rr={}
            for side in sides:
                record=row(key_for(name,side,arm,s,j,key),extract(z,side,j),steps)
                rr[side]=record
                rows.append(record)
                if side=="M":
                    shape.append(dict(arm=arm,seed=s,split=name,index=j,graph=key,
                                  beta0=z["M_beta"][0,j],beta15=z["M_beta"][-1,j]))
            if "N" in sides:
                d,n=rr["D"],rr["N"]
                u,v=[z[k+"_x"][1,j]-z[k+"_x"][0,j] for k in ("D","N")]
                denom=np.linalg.norm(u)*np.linalg.norm(v)
                cos=float((u@v)/denom) if denom>0 else None
                pd,pn=z["D_cross_power"][j],z["N_cross_power"][j]
                assert d["p1"]*pd/d["p0"]**2>=1.-1e-8 and n["p1"]*pn/n["p0"]**2>=1.-1e-8
                pairs.append(dict(arm=arm,seed=s,split=name,index=j,graph=key,
                    own1=int(d["win1"] and n["win1"]),both1=int(d["t1"] and n["t1"]),
                    own15=int(d["win"] and n["win"]),both15=int(d["ok"] and n["ok"]),
                    reverse=int(cos is not None and cos<0),cos=cos,tv=.5*abs(u-v).sum(),
                    anchor_tv=z["N_anchor_tv"][j],p0=d["p0"],D_D=d["p1"],N_N=n["p1"],
                    D_N=pd,N_D=pn,gap_D_N=z["D_cross_gap"][j],gap_N_D=z["N_cross_gap"][j],
                    matched=int(d["p1"]<pn and n["p1"]<pd)))
    for split,block in unit.items():
        keys=synth["setup"][split]["keys"]
        for side,t in block.items():
            for i,r in enumerate(t["rows"]):
                rows.append(row(key_for(split,side,"unit",-1,i,keys[i]),r,steps))
    for part,h in real["files"].items():
        f=ROOT/"anatomy"/part
        assert sha(f)==h
        with np.load(f) as data:
            z=dict(data)
        meta=json.loads(str(z["meta"]))
        arm,s=meta["label"],meta["seed"]
        rec=meta["cost"]
        clock.append(dict(arm=arm,seed=s,split="real",side="real",seconds=rec["seconds"],
            systems=rec["calls"]["systems"],cross=0))
        rows.append(row(key_for("real","real",arm,s,0,"secomb"),extract(z,"real",0),steps))
    for label,record in real["previous"].items():
        arm,s=("O",int(label[-1])) if label[0]=="o" else (label,-1)
        rows.append(row(key_for("real","real",arm,s,0,"secomb"),record["rows"][0],steps))
    assert len(steps)==len(rows)*16
    assert len(pairs)==84*22
    assert sum(r["systems"] for r in clock)==read(ROOT/"verified.json")["states"]+160
    for name,values in (("paths",rows),("steps",steps),("pairs",pairs),("times",clock),("partial",shape)):
        table(name+".csv",values)
    return rows,pairs,clock


def aggregate(z):
    valid=[r for r in z if r["ok"]]
    total={k:sum(r[k] for r in z) for k in
         ("t1","t5","t10","ok","held","ever","returned","lost","win1","win","targets","unmet")}
    total.update(n=len(z),topologies=len({r["graph"] for r in z}),
        power1=pct([r["p1"]/r["p0"] for r in z]),power=pct([r["power"]/r["p0"] for r in z]),
        ok_power=pct([r["power"]/r["p0"] for r in valid]),median_gap=med([r["gap"] for r in z]),
        mean_gap=float(np.mean([r["gap"] for r in z])),area=float(np.mean([r["area"] for r in z])),
        move=float(np.mean([r["move"] for r in z])),net=float(np.mean([r["net"] for r in z])))
    return total


def compare(left,right,pair=False):
    # Fixed Unit is matched to both seeds for the contrast but never counted as two independent runs.
    a={(r["split"],r["index"],r["seed"]):r for r in left}
    b={(r["split"],r["index"],r["seed"]):r for r in right}
    assert len(a)==len(left) and len(b)==len(right)
    if left[0]["arm"]=="unit":
        a={(part,i,s):a[part,i,-1] for part,i,s in b}
    assert a.keys()==b.keys()
    groups=defaultdict(list)
    ok="own15" if pair else "ok"
    for k,x in a.items():
        y=b[k]
        assert x["graph"]==y["graph"] and abs(x["p0"]-y["p0"])<1e-6
        good=x[ok]*y[ok]
        values=[1,y[ok]-x[ok],good,(1-x[ok])*y[ok],x[ok]*(1-y[ok])]
        if pair:
            values.extend([y["own1"]-x["own1"],y["reverse"]-x["reverse"]])
        else:
            assert abs(x["gap0"]-y["gap0"])<1e-6
            values.extend([y["held"]-x["held"],y["area"]-x["area"],
                 good*math.log(y["power"]/x["power"]),y["win"]-x["win"],y["gap"]-x["gap"]])
        groups[x["graph"]].append(values)
    m=np.array([np.sum(groups[k],0) for k in sorted(groups)])
    n=len(groups)
    reps=np.random.default_rng(1214).multinomial(n,np.full(n,1/n),size=5000)
    vals=np.vstack((m.sum(0),reps@m))
    def stat(col,den=0,kind="rate"):
        if not vals[0,den]:
            return None
        z=vals[vals[:,den]>0]
        v=z[:,col]/z[:,den]
        if kind=="log":
            v=np.expm1(v)
        if kind!="raw":
            v*=100
        return dict(delta=float(v[0]),ci=np.quantile(v[1:],[.025,.975]).tolist(),draws=len(v)-1)
    out=dict(n=len(a),graphs=n,delivery=stat(1),both=int(vals[0,2]),
             gained=int(vals[0,3]),lost=int(vals[0,4]))
    if pair:
        out.update(own1=stat(5),reverse=stat(6))
    else:
        out.update(held=stat(5),area=stat(6,kind="raw"),power=stat(7,2,"log"),
                   win=stat(8),gap=stat(9,kind="raw"))
    return out


def panels(rows,pairs):
    scores={}
    comparisons={}
    sets={k:(k,) for k in ("val_20",*STATIC,*EVENTS)}
    sets.update(main=TEST,events=EVENTS)
    for key,splits in sets.items():
        for side in ("D","N","M","pair"):
            pool=[r for r in (pairs if side=="pair" else rows)
                  if r["split"] in splits and (side=="pair" or r["side"]==side)]
            if not pool:
                continue
            buckets=defaultdict(list)
            for r in pool:
                buckets[r["arm"]].append(r)
            tag=key+"/"+side
            for name,sub in buckets.items():
                for s in ("all",0,1):
                    rec=[r for r in sub if s=="all" or r["seed"]==s]
                    if not rec:
                        continue
                    if side=="pair":
                        data={k:sum(v[k] for v in rec) for k in
                              ("own1","own15","both1","both15","reverse","matched")}
                        data.update(n=len(rec),cos=med([v["cos"] for v in rec]),
                              anchor=med([v["anchor_tv"] for v in rec]),tv=med([v["tv"] for v in rec]))
                    else:
                        data=aggregate(rec)
                    scores[f"{tag}/{name}/{s}"]=data
            for a,b in DS:
                if a in buckets and b in buckets:
                    comparisons[f"{tag}/{a}_{b}"]=compare(buckets[a],buckets[b],side=="pair")
            if side=="D" and key in ("events",*EVENTS):
                ref={(r["split"],r["index"]) for r in buckets["unit"] if r["ok"]}
                for name,sub in buckets.items():
                    if name=="unit":
                        continue
                    common=[r for r in sub if (r["split"],r["index"]) in ref]
                    scores[f"{tag}/{name}/unit_recovers"]=aggregate(common)
    return scores,comparisons


def unit_pairs(rows,pairs):
    # A deterministic reference contributes one result per graph, not per neural seed.
    stats={}
    for tag,subset in (("main",TEST),*((k,(k,)) for k in STATIC)):
        known={(r["graph"],r["side"]):r for r in rows
               if r["arm"]=="unit" and r["split"] in subset}
        keys=sorted({k for k,_ in known})
        refs=[]
        for k in keys:
            d,n=known[k,"D"],known[k,"N"]
            assert abs(d["p0"]-n["p0"])<1.e-7
            refs.append([d["win1"]*n["win1"], d["win"]*n["win"], d["ok"]*n["ok"]])
        ref=np.array(refs)
        out=dict(graphs=len(keys),own1=int(ref[:,0].sum()),own15=int(ref[:,1].sum()),
                 both15=int(ref[:,2].sum()))
        n=len(keys)
        w=np.random.default_rng(1214).multinomial(n,np.full(n,1/n),size=5000)
        for arm in ("joint","contrast","damage","damage_cond"):
            table={(r["graph"],r["seed"]):r for r in pairs if r["arm"]==arm and r["split"] in subset}
            rates=np.array([[[table[k,s][col] for col in ("own1","own15","both15")]
                             for s in (0,1)] for k in keys])
            diff=rates.mean(1)-ref
            out[arm]=dict(delta=(100*diff.mean(0)).tolist(),
                          ci=np.quantile(w@diff*(100/n),[.025,.975],axis=0).tolist())
        stats[tag]=out
    return stats


if __name__=="__main__":
    training=verify_training()
    paths,pairs,clock=collect()
    scores,comparisons=panels(paths,pairs)
    data=dict(training=training,scores=scores,paired=comparisons,unit_pairs=unit_pairs(paths,pairs),
        times=dict(systems=sum(r["systems"] for r in clock),cross=sum(r["cross"] for r in clock)),
        source=sha(Path(__file__)),files={f.name:sha(f) for f in DEST.glob("*.csv")})
    with (DEST/"results.json").open("x",encoding="utf8") as f:
        json.dump(data,f,allow_nan=False,indent=1)
    print("Checked",len(paths),"trajectories",len(pairs),"paired",len(comparisons),"contrasts")
    for arm in NAMES:
        print(arm,*[scores.get(f"main/pair/{arm}/all",{}).get(x) for x in ("own1","own15","both15","cos")],
              *[scores.get(f"main/{w}/{arm}/all",{}).get("ok") for w in ("D","N","M")],
              scores.get(f"events/D/{arm}/all",{}).get("ok"))

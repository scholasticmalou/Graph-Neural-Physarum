"""X11 evidence: direct NPZ checks and reproducible, paired summaries without training imports."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import csv
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
FOLDER=ROOT/"archive/micro_path_scale_20261215"
OUT=Path(sys.argv[1])
STEM="GENFP_MICRO_PATH_SCALE_2026-12-15"
SIZES=(42,150,300)
ARMS=("err","gru","half","joint","damage","unit")
SCOPE=("D","N","event")
TV=lambda a,b:.5*np.abs(a-b).sum(-1)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
manifest={}
def avg(a):
    return float(np.mean(a)) if len(a) else None


def table(label,rows):
    assert rows
    p=OUT/(STEM+"_"+label+".csv")
    with p.open("x",encoding="utf8",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    manifest[p.name]=sha(p)


def sources():
    src=FOLDER/"panels.json"
    assert sha(src)=="0732b141ca6ad3fb941ca83fbd990a6d10871d42d69168f55a9f632b9b0bf1e6"
    assert sha(ROOT/"experiments/protocols"/(STEM+".md"))==read(src)["stamp"]["spec"]
    check=FOLDER/"review/done.json"
    assert sha(check)=="0a5e1a88d25d9505e37979a67d1920644b41b3a906061fb811211703f67e7e83"
    panels,geo={},{}
    for name,sig in read(src)["panels"].items():
        m=FOLDER/"inputs"/("panel_"+name+".json")
        assert sha(m)==sig and sha(m.with_suffix(".pt"))==read(m)["data"]
        file=FOLDER/"review"/(name+".npz")
        assert sha(file)==read(check)["geometry"][name]
        panels[name]=read(m)
        with np.load(file) as z:
            geo[name]={k:z[k] for k in z.files}
    for filename in ("panel","check","placement","scale","attribution"):
        script=Path(__file__).with_name("p2_x11_"+filename+".py")
        digests=[read(src)["stamp"]["source"],read(check)["code"],
                  read(FOLDER/"placement/complete.json")["lock"]["source"],
                  read(FOLDER/"scale/complete.json")["lock"]["run"],read(FOLDER/"audit/complete.json")["code"]]
        assert sha(script)==digests[("panel","check","placement","scale","attribution").index(filename)]
    return panels,geo


def placements():
    directory=FOLDER/"placement"
    assert sha(directory/"complete.json")=="9b292984d543b0abb108da26cf4fa388bd5f153be88007250c564aed61f7a78e"
    records=[]
    moves=[]
    counts=Counter()
    groups=("same","interval","box")
    for key,proof in read(directory/"complete.json")["files"].items():
        file=directory/(key+".json")
        assert sha(file)==proof
        raw=read(file)
        info=raw["info"]
        counts.update(raw["costs"])
        assert sha(file.with_suffix(".npz"))==raw["digest"]
        with np.load(file.with_suffix(".npz")) as z:
            x,y,s,f,cand,cap,q,qmin=map(z.__getitem__,("x","y","s","f","z","cap","q","qmin"))
            i=info["i"]
            assert np.array_equal(cand[:,i],np.full(len(q),y[i]))
            assert np.max(abs(TV(cand,x)-TV(y,x)))<2.e-11
            assert np.max(abs(cand.sum(1)-1))<2.e-11
            high=np.maximum(s,f)
            low=np.minimum(s,f)
            inside=(cand<=high+1.e-12).all(1)&(cand>=low-1.e-12).all(1)
            same=inside & (abs(TV(cand,s)-TV(y,s))<2.e-11)
            hit=np.where(same,0,np.where(inside,1,2))
            service=(qmin-np.abs(q[:,cap])<=1.e-6).all(1)
            restore=service & (abs(q[:,i])/z["ref"] >= info["pre_dp"]-1.e-10)
            for count,t in enumerate(raw["trials"]):
                assert t["service"]==service[count] and t["restore"]==restore[count]
                assert hit[count]<=groups.index(t["mode"])
                moves.append(dict(id=info["id"],trial=count,actual=groups[hit[count]],**t))
            for m,name in enumerate(groups):
                mask=hit<=m
                cand_ids=np.flatnonzero(mask)
                safe=np.flatnonzero(mask&service)
                strict=np.flatnonzero(mask&restore)
                trial=lambda k:raw["trials"][k]
                weak=[k for k in cand_ids if trial(k)["target"] and trial(k)["new"]==0]
                def row(key,ids):
                    k=int(ids[0]) if len(ids) else -1
                    return {key:int(k>=0),key+"_idx":k,key+"_power":trial(k)["pct"] if k>=0 else None,
                            key+"_move":trial(k)["relocation"] if k>=0 else None}
                records.append(dict(**info,domain=name,no_new=int(len(weak)>0),
                     **row("service",safe),**row("restore",strict)))
    assert len(records)==177
    table("WITNESSES",records)
    table("TRIALS",moves)
    groupset=[]
    for mode in groups:
        for label,pred in [("all",lambda r:True),("addition",lambda r:r["rise"]),
                          ("ceiling",lambda r:r["rise"] and r["ceiling"]),
                          ("id",lambda r:r["split"]=="id_24"),("ood",lambda r:r["split"]=="ood_42"),
                          ("s0",lambda r:r["seed"]==0),("s1",lambda r:r["seed"]==1)]:
            sub=[r for r in records if r["domain"]==mode and pred(r)]
            for goal in ("service","restore"):
                ok=[r for r in sub if r[goal]]
                groupset.append(dict(domain=mode,group=label,goal=goal,n=len(sub),found=len(ok),
                    no_new=sum(x["no_new"] for x in sub),
                    median_cost=float(np.median([r[goal+"_power"] for r in ok])) if ok else None,
                    non_increasing=sum(r[goal+"_power"]<=1.e-9 for r in ok),
                    median_tv_pct=float(np.median([100*r[goal+"_move"] for r in ok])) if ok else None))
    table("REACH",groupset)
    return counts


def far_mask(edges,valid,i):
    a,b=edges
    active=np.isin(edges,edges[:,i]).any(0)&valid
    for _ in range(2):
        active=valid&np.isin(edges,edges[:,active]).any(0)
    return valid&~active


def exits(panels,geometry):
    root=FOLDER/"audit"
    assert sha(root/"complete.json")=="7240bc68eb9bf315fd9b508e8011d09408db153abfa903d8e455f42a6128fe51"
    rows=[]
    stats=Counter()
    for name,sig in read(root/"complete.json")["jobs"].items():
        file=root/(name+".json")
        assert sha(file)==sig
        rec=read(file)
        stats.update(rec["count"])
        if not rec["exits"]:
            continue
        assert sha(file.with_suffix(".npz"))==rec["detail"]
        first=rec["exits"][0]
        n=str(first["tag"])
        geom=geometry[n]
        side=first["side"]
        if n.isdigit():
            path=FOLDER/"scale"/(n+"_err_"+str(first["seed"])+"_"+side+".npz")
        else:
            path=ROOT/"archive/micro_first_swap_20261215"/("sq"+str(first["seed"]))/("e_event_"+n+"_D.npz")
        assert sha(path)==rec["source"]
        with np.load(path) as z:
            x=z["x"]
        with np.load(file.with_suffix(".npz")) as pack:
            good=(pack["floor"][None]-np.abs(pack["q"])<=1.e-6)|~pack["targets"][None]
            grid=pack["watts"]
            pre,post=pack["pre"],pack["post"]
            for j,row in enumerate(rec["exits"]):
                k=row["parent"]
                edges=geom["edge"][k]
                valid=geom["valid"][k]
                far=far_mask(edges,valid,row["i"])
                assert row["graph"]==panels[n]["keys"][k]
                for label,values in (("pre",pre),("post",post)):
                    assert abs(row[label+"_far"]-values[j,far].sum())<1.e-9
                    assert abs(-row["loss"]-values[j].sum())<1.e-8
                safe=good[:,j].all(1)
                assert not safe[0] and (row["phase"]=="safe")==safe.any()
                assert (row["phase"]=="uncovered")==bool(not good[:,j].any(0).all())
                assert row["efficient"]==int((safe&(grid[:,j]<=grid[0,j]*(1.+1.e-10))).any())
                t,idx=row["t"],row["idx"]
                dx=abs(x[t+1,idx]-x[t,idx])
                revenue=np.minimum(pre[j],0)+np.minimum(post[j],0)
                row.update(remote_edges=far.sum()/valid.sum(),remote_tv=dx[far].sum()/dx.sum(),
                    remote_adverse=revenue[far].sum()/revenue.sum(),adverse_delta=revenue[far].sum()/revenue.sum()-dx[far].sum()/dx.sum(),
                    grid_mask="".join(map(str,safe[1:].astype(int))),
                    best_pct=100*(grid[safe,j].min()/grid[0,j]-1) if safe.any() else None)
                rows.append(row)
    table("EXITS",rows)
    facts=[]
    for size in ("history",*SIZES):
        for side in SCOPE:
            subset=[r for r in rows if r["side"]==side and
                    ((size=="history" and isinstance(r["tag"],str)) or size==r["tag"])]
            if not subset:continue
            enriched=[r for r in subset if r["inc"]]
            facts.append(dict(n=size,side=side,total=len(subset),gain=len(enriched),
                gain_top=sum(r["top"] for r in enriched),gain_far=sum(r["far_bad"] for r in enriched),
                gain_major=sum(r["far_major"] for r in enriched),gain_size=sum(r["far_size"] for r in enriched),
                outside=sum(r["active"]==0 for r in subset),safe=sum(r["phase"]=="safe" for r in subset),
                efficient=sum(r["efficient"] for r in subset),below_start=sum(r["below_start"] for r in subset),
                conflict=sum(r["phase"]=="conflict" for r in subset),
                uncovered=sum(r["phase"]=="uncovered" for r in subset),
                **{k:avg([r[k] for r in subset]) for k in ("remote_edges","remote_tv","remote_adverse","adverse_delta","effective","selected")}))
    table("EXIT_SUMMARY",facts)
    return rows,stats


def trajectories(panels, exits):
    directory=FOLDER/"scale"
    src=directory/"complete.json"
    assert sha(src)=="11021705396ab365e3bdf43a0c9e6fa98c60e0d1d194e7a94fbd51a5623be2c2"
    info=read(src)
    expected=Counter((str(r["tag"]),r["seed"],r["side"],r["idx"]) for r in exits if isinstance(r["tag"],int))
    checked=Counter()
    cases,logs,series={},[],[]
    start={}
    for name,files in info["jobs"].items():
        for side,stamp in files.items():
            rec=directory/(name+"_"+side+".json")
            assert sha(rec)==stamp
            meta=read(rec)
            assert meta["lock"]==info["lock"] and meta["digest"]==sha(rec.with_suffix(".npz"))
            size,seed,arm=meta["tag"],meta["seed"],meta["arm"]
            panel=panels[str(size)]
            k=meta["n"]
            assert meta["ledger"]["all_systems"]==meta["ledger"]["equilibria"]==16*k
            assert meta["writes"]==(0 if arm=="unit" else 15)
            logs.append(dict(size=size,seed=seed,arm=arm,side=side,n=k,steps=16*k,reverse=meta["gradients"],
                 time=meta["seconds"],residual=meta["residual"],mass=meta["ledger"]["peak_mass"],
                 corrections=len(meta["fixes"]),file=meta["digest"]))
            with np.load(rec.with_suffix(".npz")) as z:
                x,q,floor,target,p=map(z.__getitem__,("x","Q","qmin","tgt","power"))
                failed=(floor[None]-abs(q)>1.e-6)&target[None]
                missed=failed.sum(2)
                good=missed==0
                np.testing.assert_array_equal(good,z["ok"])
                np.testing.assert_allclose(x.sum(2),1.,rtol=0,atol=1.e-10)
                assert good.shape==(16,k) and np.isfinite(p).all() and p.min()>0
                assert (good[0]==(side!="event")).all()
                assert np.array_equal(good,z["cap_deficit"].max(2)<=1.e-6)
                cap=target.sum(1)
                margin=np.where(target,(abs(q)-floor+1.e-6)/np.maximum(floor,.1),np.inf).min(2)
                area=z["cap_deficit"][1:].max(2).sum(0)
                rel=p/p[0]
                win=good&(rel<1.-1.e-8)
                move=TV(x[1:],x[:-1]).sum(0)
                net=TV(x[-1],x[0])
                if (size,side) not in start:
                    start[size,side]=(x[0].copy(),p[0].copy(),q[0].copy(),floor.copy())
                for original,other in zip(start[size,side],(x[0],p[0],q[0],floor)):
                    np.testing.assert_allclose(original,other,rtol=1.e-8,atol=1.e-8)
                dose=z["theta"] if "theta" in z else None
                if arm=="half":
                    assert (dose==.5).all()
                for j in range(k):
                    idx=panel["events"][j]["graph_idx"] if side=="event" else j
                    graph=panel["keys"][idx]
                    assert cap[j]==panel["descriptors"][idx]["caps"]
                    ever=bool(good[:,j].any())
                    first=int(good[:,j].argmax()) if ever else 16
                    reexit=np.flatnonzero(good[:-1,j]&~good[1:,j])
                    stable=int(np.flatnonzero(~good[:,j])[-1]+1) if not good[:,j].all() else 0
                    held=int(ever and not len(reexit))
                    if len(reexit) and arm=="err":
                        checked[str(size),seed,side,j]+=1
                    base=dict(n=size,seed=seed,arm=arm,side=side,idx=j,parent=idx,graph=graph)
                    row=dict(**base,caps=int(cap[j]),miss0=int(missed[0,j]),miss=int(missed[-1,j]),
                      ok1=int(good[1,j]),ok=int(good[-1,j]),ever=int(ever),first=first,stable=stable,held=held,
                      first_end=int(first==15),failed_steps=int((~good[1:,j]).sum()),area=area[j],
                      win1=int(win[1,j]),win=int(win[-1,j]),power=p[-1,j],p0=p[0,j],relative=rel[-1,j],
                      mean=rel[1:,j].mean(),net=net[j],move=move[j],margin=margin[-1,j],
                      theta1=None if dose is None else dose[0,j],theta15=None if dose is None else dose[-1,j],
                      states="".join(str(int(i)) for i in good[:,j]))
                    cases[size,arm,seed,side,j]=row
                    for t in range(16):
                        series.append(dict(**base,t=t,ok=int(good[t,j]),unserved=int(missed[t,j]),
                                       rel=rel[t,j],slack=margin[t,j],dose=dose[t,j] if dose is not None and t<15 else None))
    assert expected==checked and len(logs)==99 and len(cases)==3168
    for size in SIZES:
        for a,b in zip(start[size,"D"],start[size,"N"]):
            np.testing.assert_allclose(a,b,atol=1.e-8,rtol=1.e-8)
    for (n,arm,seed,side,j),row in cases.items():
        anyseed=[cases[n,tag,s,side,j] for tag in ARMS for s in ([-1] if tag=="unit" else [0,1])]
        row.update(common=int(all(t["ok"] for t in anyseed)),witness=int(any(t["ever"] for t in anyseed)))
    table("PATHS",list(cases.values()))
    table("STEPS",series)
    table("LEDGER",logs)
    return cases,logs


def interval(matrix,weights,kind):
    numer=weights@matrix[:,0]
    denom=weights@matrix[:,1]
    if denom[0]==0:
        return [None]*3
    val=numer[denom>0]/denom[denom>0]
    if kind=="power":
        val=100*np.expm1(val)
    else:
        val*=100
    return [val[0],*np.quantile(val[1:],[.025,.975])]


def reduce_panel(cases):
    panels=[]
    scores=[]
    comparisons=[]
    weights=np.vstack((np.ones(24),np.random.default_rng(1214).multinomial(24,[1/24]*24,size=5000)))
    for n in SIZES:
        for tag in ARMS:
            seeds=[-1] if tag=="unit" else [0,1]
            subset=[v for k,v in cases.items() if k[:2]==(n,tag)]
            for s in ["all",*seeds]:
                runs=subset if s=="all" else [r for r in subset if r["seed"]==s]
                D=[v for v in runs if v["side"]=="D"]
                together=lambda v,k:v[k] and cases[n,tag,v["seed"],"N",v["idx"]][k]
                both=[v for v in D if together(v,"win")]
                common=set.intersection(*[{r["idx"] for r in both if r["seed"]==j}
                                         for j in seeds if s=="all" or s==j])
                scores.append(dict(n=n,arm=tag,seed=s,total=len(D),T1=sum(together(v,"win1") for v in D),
                      T15=len(both),both_ok=sum(together(v,"ok") for v in D),intersection=len(common),
                      s0=sum(v["seed"]==0 for v in both),s1=sum(v["seed"]==1 for v in both)))
                for group in SCOPE:
                    bag=[v for v in runs if v["side"]==group]
                    safe=[v for v in bag if v["ok"]]
                    failed=[v for v in bag if not v["ok"]]
                    common=[v for v in bag if v["common"]]
                    pct=lambda z:float(100*np.expm1(np.log([i["relative"] for i in z]).mean())) if z else None
                    panels.append(dict(n=n,arm=tag,seed=s,side=group,total=len(bag),
                        **{k:sum(v[k] for v in bag) for k in ("ok1","ok","win","win1","ever","held","witness","first_end")},
                        **{k:avg([v[k] for v in bag]) for k in ("miss0","miss","area","stable","first","failed_steps","net","move")},
                        coverage=100*(1-sum(v["miss"] for v in bag)/sum(v["caps"] for v in bag)),
                        single=sum(r["miss"]==1 for r in failed),max2=sum(r["miss"]<=2 for r in failed),
                        safe_pct=pct(safe),common=len(common),common_pct=pct(common),
                        dose=avg([v["theta1"] for v in bag if v["theta1"] is not None])))
        for other in ARMS[1:]:
            for side in SCOPE:
                arr=np.zeros((24,6))
                for v in cases.values():
                    if (v["n"],v["arm"],v["side"])!=(n,"err",side):continue
                    u=cases[n,other,-1 if other=="unit" else v["seed"],side,v["idx"]]
                    assert u["graph"]==v["graph"]
                    b=arr[v["parent"]]
                    b[:4]+=[v["ok"]-u["ok"],1,v["held"]-u["held"],1]
                    if v["ok"] and u["ok"]:
                        b[4:]+=[np.log(v["power"]/u["power"]),1]
                for k,metric in enumerate(("end","held","power")):
                    value,lo,hi=interval(arr[:,2*k:2*k+2],weights,metric)
                    comparisons.append(dict(n=n,ref=other,side=side,metric=metric,
                       count=int(arr[:,2*k+1].sum()),value=value,lo=lo,hi=hi))
    table("PANELS",panels)
    table("SCORES",scores)
    table("PAIRED",comparisons)


def main():
    panels,geo=sources()
    manifest_data=[]
    for tag,d in panels.items():
        for j,r in enumerate(d["descriptors"]):
            manifest_data.append(dict(tag=tag,id=j,graph=d["keys"][j],**r))
    placement=placements()
    exit_records,grid=exits(panels,geo)
    data,ledger=trajectories(panels,exit_records)
    reduce_panel(data)
    table("GEOMETRY",manifest_data)
    counts=dict(generator=sum(d["counts"]["all_systems"] for d in panels.values()),
          placement=placement,grid=grid,forward=sum(q["steps"] for q in ledger),
          reverse=sum(q["reverse"] for q in ledger),refine=sum(q["corrections"] for q in ledger),
          maximum=max(q["residual"] for q in ledger),
          runtime=sum(q["time"] for q in ledger))
    with (OUT/(STEM+"_CHECK.json")).open("x",encoding="utf8") as f:
        json.dump(dict(code=sha(Path(__file__)),counts=counts,tables=manifest),f,indent=2,allow_nan=False)
    print(counts,len(data),"trajectories",len(exit_records),"crossings")


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=False)
    main()

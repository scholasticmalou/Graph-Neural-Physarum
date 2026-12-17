"""X4a offline ordering: delivered trajectories only, no fitted gate or model."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import sys
import numpy as np

from p2_suffix import (X1,X2,X3,GATE,GEOM,INTACT,TEST,EVENTS,LEARN,PAIRS,SCHEMES,
    TOL,SCALE,DELTA,EPS,SIGN,T,packet,sha,lock,gates,read,rows,table,write,
    losses,suffix,residence,envelope,reject)

SOURCES=((GATE,{"f":""}),(X1,{"s":"shared_","h":"half_","r":"sparse_"}),
         (X2,{"rq":"rq_","ha":"ha_","ra":"ra_","aq":"aq_","soft":"soft_"}),
         *((X3,{k:""}) for k in LEARN))


@dataclass
class Record:
    arm:str
    first:int
    stay:int
    held:bool
    energy:np.ndarray
    rho:np.ndarray
    values:dict


def data():
    legacy={}
    for r in rows(X3/"analysis/paths.csv"):
        key=(r["split"],r["side"],int(r["seed"]),int(r["index"]),r["graph"],r["arm"])
        assert key not in legacy
        legacy[key]=r
    out=defaultdict(dict)
    init={}
    x3=read(X3/"finished.json")
    with np.load(GEOM) as z:
        geom=dict(z)
    for part in (*INTACT,*EVENTS):
        bare=part.removeprefix("event_")
        indices=([e["graph_idx"] for e in x3["setup"][part]["events"]] if part in EVENTS
                 else np.arange(len(x3["setup"][part]["keys"])))
        for seed in (0,1):
            for src,labels in SOURCES:
                with packet(part,seed,src,next(iter(labels))) as (z,meta):
                    for side in (("D",) if part in EVENTS else ("D","N","M")):
                        prefix = side+"_"
                        req=z[prefix+"qmin"]
                        np.testing.assert_allclose(req,geom[bare+"_qmin"][indices],atol=1.e-12,rtol=0)
                        for arm,sub in labels.items():
                            head=prefix+sub
                            q,p,x,cap,gap=(z[head+k] for k in ("Q","power","x","tgt","cap_deficit"))
                            assert q.shape==gap.shape==x.shape and p.shape==(T+1,len(indices))
                            assert cap.shape==req.shape and cap.any(1).all() and (p>0).all()
                            assert all(np.isfinite(v).all() for v in (q,p,x,gap))
                            ref=init.setdefault((part,seed,side),(q[0],p[0],x[0],cap))
                            for v,w in zip(ref,(q[0],p[0],x[0],cap),strict=True):
                                np.testing.assert_allclose(v,w,atol=1.e-10,rtol=1.e-10)
                            short=np.maximum(0.,np.where(cap,req-abs(q),0.))
                            np.testing.assert_allclose(short,gap,atol=1.e-11,rtol=0.)
                            rho=np.log1p((np.maximum(0.,short-TOL)/np.maximum(req,.1)).max(-1)).T
                            power=np.log(p.T/p.T[:,:1])
                            assert np.array_equal(rho==0.,gap.max(-1).T<=TOL)
                            tt,ss,held=residence(rho)
                            loss=losses(rho[:,1:],power[:,1:])
                            # The number of bad suffixes in T1..T is the last bad step index.
                            np.testing.assert_array_equal(loss["bad_suffix_count"],np.maximum(ss-1,0))
                            for j,k in enumerate(meta["keys"]):
                                key=part,side,seed,j,k
                                assert arm not in out[key]
                                info=legacy.get((*key,arm))
                                if info is not None:
                                    assert info["states"]=="".join(map(str,(rho[j]==0.).astype(int)))
                                    assert int(info["held"])==held[j]
                                    assert abs(float(info["power"])-p[-1,j])<1.e-9
                                    assert int(info["first"])==(tt[j] if tt[j]<=T else -1)
                                out[key][arm]=Record(arm,int(tt[j]),int(ss[j]),bool(held[j]),
                                          power[j,1:],rho[j,1:],{n:float(v[j]) for n,v in loss.items()})
    assert len(out)==542 and all(len(z)==12 for z in out.values())
    assert len(legacy)==542*11
    return out


def panel(part,b):
    if part in EVENTS:
        return "event"
    if part in TEST:
        return b
    return "equal_"+b


def diff(a,b):
    return {k:b.values[k]-a.values[k] for k in SCHEMES}


def quality(a,b):
    # a is the held, at-least-as-early service with lower terminal and sustained power.
    if not (a.held and b.held and a.first<=b.first):
        return False
    st=max(b.first-1,0)
    bound=np.log(.98)
    return (a.energy[-1]-b.energy[-1]<=bound and
            (a.energy[st:]-b.energy[st:]).mean()<=bound)


def lifecycle(a,b):
    if a.held and b.first<=T and not b.held:
        return "relapse"
    if a.held and b.first>T:
        return "never"
    if quality(a,b):
        return "deep"
    return None


def check_original(pairs):
    original={}
    for r in rows(X3/"mechanism/objective.csv"):
        if (r["before"],r["after"]) not in PAIRS:
            continue
        key=(r["before"],r["after"],r["split"],r["side"],int(r["seed"]),int(r["idx"]))
        assert key not in original
        original[key]=r
    assert len(original)==796
    err=0.
    for v in pairs:
        if v["part"].startswith("equal"):
            continue
        r=original.pop((v["ref"],v["learn"],v["split"],v["part"],v["seed"],v["index"]))
        err=max(err,abs(v["old"]-float(r["change"])))
        for key,name in (("first0","ta"),("first","tb")):
            assert int(r[key])==(v[name] if v[name]<=T else -1)
    assert len(original)==0 and err<1.e-11
    return err


def classify(groups):
    main,monitor,good,secondary,delay=[],[],[],[],[]
    for (part,side,seed,j,graph),arms in sorted(groups.items()):
        base=dict(split=part,part=panel(part,side),side=side,seed=seed,index=j,graph=graph)
        for left,right in PAIRS:
            a,b=arms[left],arms[right]
            lost=a.held and not b.held and b.first<=T
            earlier="same" if a.first==b.first else ("learn_first" if b.first<a.first else "ref_first")
            isgood=left if quality(a,b) else (right if quality(b,a) else "")
            group=lifecycle(a,b) or "other"
            one=dict(**base,ref=left,learn=right,group=group,ta=a.first,tb=b.first,sa=a.stay,sb=b.stay,
                     held_a=int(a.held),held_b=int(b.held),timing=earlier,deep=isgood,**diff(a,b))
            main.append(one)
            if isgood:
                good.append(dict(**base,ref=left,learn=right,preferred=isgood,
                                 **(diff(a,b) if isgood==left else diff(b,a))))
            if lost:
                info=dict(**one,peak=float(b.rho[b.first:].max()),early=int(b.first<a.first),
                          same_stay=int(a.stay==b.stay),score_a=a.values["old"],score_b=b.values["old"])
                for how in ("max","smooth"):
                    low,high=envelope(a.rho,a.energy,b.rho,b.energy,how)
                    info[how+"_low"]=low
                    info[how+"_high"]=high
                    for scheme in (how,how+"_gate","limit" if how=="max" else "smooth_limit"):
                        assert low-SIGN<=info[scheme]<=high+SIGN
                monitor.append(info)
        for a,b in combinations(arms.values(),2):
            for x,y in ((a,b),(b,a)):
                case=lifecycle(x,y)
                if case:
                    secondary.append(dict(**base,prefer=x.arm,other=y.arm,case=case,
                             ordered=int(x.first<=y.first),later=int(y.stay>x.stay),**diff(x,y)))
                    break
        if part in EVENTS:
            for arm,x in arms.items():
                if x.held or x.first>T:
                    continue
                # Raise a run of zeros immediately after the first hit; later errors stay fixed.
                t=x.first-1
                z=x.rho.copy()
                u=t+int((z[t:]>0).argmax())
                assert t>=0 and u>t and z[u]>0 and not z[t:u].any()
                z[t:u]=1.e-6
                mod=losses(z,x.energy)
                shifted=residence(np.r_[.1,z])
                assert shifted[0]>x.first and shifted[1]==x.stay
                d={k:float(mod[k])-x.values[k] for k in SCHEMES}
                assert min(d.values())>=-SIGN
                delay.append(dict(**base,arm=arm,first=x.first,altered=int(shifted[0]),stay=x.stay,**d))
    assert len(main)==1084
    return main,monitor,good,secondary,delay


def summary(rr):
    return dict(n=len(rr),graphs=len({v["graph"] for v in rr}),
                **{k:sum(float(v[k])>SIGN for v in rr) for k in SCHEMES})


def summaries(data,groupkeys):
    out=defaultdict(list)
    for r in data:
        out[tuple(r[k] for k in groupkeys)].append(r)
    return [dict(**dict(zip(groupkeys,k,strict=True)),**summary(v)) for k,v in sorted(out.items())]


def ranking(rr):
    graphs=sorted({r["graph"] for r in rr})
    assert graphs
    M=np.array([[r[k] for k in SCHEMES] for r in rr])
    count=np.array([[(r["graph"]==k) for r in rr] for k in graphs],int)
    n=len(graphs)
    weights=np.random.default_rng(1214).multinomial(n,[1/n]*n,5000)@count
    rates=weights@(M>SIGN)/weights.sum(1,keepdims=True)
    return {k:dict(win=int((v>SIGN).sum()),tie=int((abs(v)<=SIGN).sum()),lose=int((v< -SIGN).sum()),
                   new=int(((M[:,0]<=SIGN)&(v>SIGN)).sum()),hurt=int(((M[:,0]>SIGN)&(v<=SIGN)).sum()),
                   mean=float(v.mean()),median=float(np.median(v)),ci=np.quantile(rates[:,i],[.025,.975]).tolist())
            for i,(k,v) in enumerate(zip(SCHEMES,M.T,strict=True))}


def run(dest):
    check=gates()
    snapshot=lock()
    groups=data()
    main,bad,good,others,delay=classify(groups)
    err=check_original(main)
    primary={}
    for ref,n,lower in (("h",40,39),("sq0",64,62)):
        rr=[r for r in bad if r["ref"]==ref and r["part"]=="event"]
        assert len(rr)==n and sum(r["old"]< -SIGN for r in rr)==lower
        bounds={key:dict(impossible=sum(v[key+"_high"]<=SIGN for v in rr),
                         unavoidable=sum(v[key+"_low"]>SIGN for v in rr)) for key in ("max","smooth")}
        case=next(r for r in rr if r["split"]=="event_ood_42" and r["index"]==19 and r["seed"]==0)
        assert (case["ta"],case["tb"],case["sa"],case["sb"])==(7,7,7,15 if ref=="h" else 14)
        primary[ref]=dict(**summary(rr),score=ranking(rr),bounds=bounds,ood19=case)
        print(ref,summary(rr),bounds)
        print("OOD19", {k:round(case[k],6) for k in (*SCHEMES,"max_high")})
    case_summary={}
    for group in ("relapse","never","deep"):
        for split in ("event","D","N","M","equal_D","equal_N","equal_M"):
            rr=[r for r in others if r["case"]==group and r["part"]==split]
            if not rr:
                continue
            case_summary[group+"/"+split]=dict(**summary(rr),score=ranking(rr))
    safe={}
    for lab,parts in (("closed",("event",)),("intact",("D","N")),("M",("M",)),("equal",("equal_D","equal_N","equal_M"))):
        rr=[r for r in good if r["part"] in parts]
        if rr:
            safe[lab]=dict(**summary(rr),score=ranking(rr))
    count_safe=0
    for rr in groups.values():
        for r in rr.values():
            if not np.any(r.rho):
                count_safe+=1
                assert all(r.values[k]==r.values["old"] for k in SCHEMES[:-2])
    print("deep", {k:{m:v[m] for m in ("n","old","smooth_gate","limit")} for k,v in safe.items()})
    print("stress",[(k,v["n"],v["smooth_gate"],v["limit"]) for k,v in case_summary.items() if "event" in k])
    print("delay",summary(delay))
    sections = []
    for cols in (("seed",),("split",),("timing",)):
        for z in summaries([v for v in bad if v["part"]=="event"],["ref",*cols]):
            sections.append(dict(arm=z.pop("ref"),by=cols[0],stratum=z.pop(cols[0]),**z))
    dest.mkdir(exist_ok=False)
    for name,vals in (("pairs",main),("losses",bad),("good",good),("stress",others),("delays",delay),
             ("groups",sections),("panels",summaries(others,["part","case"])),
             ("deep",summaries(good,["part","ref","preferred"]))):
        table(dest/(name+".csv"),vals)
    total={**check,"history_max_error":err,"paths":len(groups)*12,"fully_safe":count_safe,
           "pairs":len(main),"scale":SCALE,"delta":DELTA,"epsilon":EPS}
    write(dest/"rank.json",dict(primary=primary,deep=safe,stress=case_summary,delay=summary(delay),
          check=total,sources=snapshot,scripts={p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name("p2_suffix.py"))},
          files={p.name:sha(p) for p in dest.glob("*.csv")}))


if __name__=="__main__":
    run(Path(sys.argv[1]))

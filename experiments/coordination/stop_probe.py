"""Cross-fitted, passive tests of the value of continuing a verified design path."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from .report_c3 import save
from ..unification.budget_delivery import select

ROOT = Path("archive/genfp_c4_stop_20261217")
FORK = Path("archive/genfp_c4_fork_20261217")
SCRIPT = Path(__file__).parent
PROTOCOL = Path("experiments/protocols/GENFP_C4_STOP_2026-12-17.md")
DEPTH = ("observed","proposal","hidden")
T = 15


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def records():
    sets = defaultdict(list)
    with np.load(FORK/"base.npz") as a:
        old = dict(a)
    for path in sorted(ROOT.glob("*.npz")):
        info = read(path.with_suffix(".json"))
        assert info["sha"]==digest(path) and info["protocol"]==digest(PROTOCOL)
        assert info["extractor"]==digest(SCRIPT/"stop_states.py")
        wireless = path.stem in ("train","valid")
        if wireless:
            assert info["radio"]==digest(SCRIPT/"stop_radio.py")
        with np.load(path) as a:
            for block in info["blocks"]:
                for seed in (0,1):
                    prefix=f"{block['block']}/{seed}/"
                    p,ok,features=(a[prefix+k] for k in ("p","ok","features"))
                    if not wireless:
                        k=path.stem+"/"+prefix
                        np.testing.assert_array_equal(p.T,old[k+"cost"])
                        np.testing.assert_array_equal(ok.T,old[k+"ok"])
                    for i,r in enumerate(block["items"]):
                        group = "radio" if wireless else "transport"
                        fold = int(sha256(r["graph"].encode()).hexdigest()[:12],16)%5
                        if wireless:
                            fold = int(path.stem=="valid")
                        sets[group,seed].append((r["task"],r["graph"],r["case"],fold,
                                                 p[i],ok[i],features[i]))
    return sets


def auc(y,p):
    n = int(y.sum())
    if n==0 or n==len(y):
        return None
    return float((rankdata(p)[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))


def logit(x,y,q):
    """L2 penalty 1/2 ||w||^2, unpenalized bias; use training moments only."""
    y=y.astype(float)
    if not len(y):
        raise ValueError("No training examples")
    if np.ptp(y)==0:
        return np.full(len(q), y.mean())
    mu, sd = x.mean(0),x.std(0)
    sd[sd<1.e-10] = 1.
    x=(x-mu)/sd
    def fn(w):
        s=x@w[:-1]+w[-1]
        err=expit(s)-y
        return ((np.logaddexp(0.,s)-y*s).sum()+.5*w[:-1]@w[:-1],
                np.r_[x.T@err+w[:-1],err.sum()])
    result=minimize(fn,np.zeros(x.shape[-1]+1),jac=True,method="L-BFGS-B",
                    options={"maxiter":1500,"ftol":1e-11})
    assert result.success,result.message
    return expit(((q-mu)/sd)@result.x[:-1]+result.x[-1])


def predict(features,labels,valid,fold,radio):
    out = np.full(valid.shape,np.nan)
    for k in ([1] if radio else range(5)):
        train=(fold!=k)[:,None]&valid
        test=(fold==k)[:,None]&valid
        if test.any():
            out[test] = logit(features[train],labels[train],features[test])
    return out


def prefix(p,ok,radio):
    # Argmin on the prefix alone; -1 is never used as a valid history index.
    pick=select((-p if radio else p).T,ok.T)[1].T
    best=np.take_along_axis(p,pick.clip(min=0),axis=1)
    return pick,np.where(pick>=0,best,0.)


def halt(mask):
    return np.where(mask.any(1),mask.argmax(1),T)


def median(x):
    return float(np.median(x)) if len(x) else None


def cost_match(steps, reference_error):
    # Exact expected cost of an observation-blind mixture of adjacent budgets.
    t=float(steps.mean())
    k=int(np.floor(t))
    w=t-k
    return (1-w)*reference_error[:,k]+w*reference_error[:,min(k+1,T)]


def score(rows,seed,radio,stats,probes,curves,raw,actions):
    task,graph,case,fold,p,ok,state=map(np.array,zip(*rows))
    assert p.shape==ok.shape==(len(rows),16) and state.shape[1]==T
    assert (p>0).all()
    n=len(task)
    test = fold==1 if radio else np.ones(n,bool)
    i=np.arange(n)
    sign=1 if radio else -1
    pick,best=prefix(p,ok,radio)
    record=(pick==np.arange(T+1))
    success=ok & ((task[:,None]=="M-event") | radio | (p<p[:,:1]*(1-1e-8)))
    found=np.maximum.accumulate(success,axis=1)
    rec=pick>=0
    first=halt(success)
    stall=halt(found & ~record & (np.arange(T+1)>0))
    # No future reading enters these features. The target uses the original suffix.
    obs=np.stack([p/p[:,:1],best/p[:,:1],ok,record,rec,
                  np.diff(p,axis=1,prepend=p[:,:1])/p[:,:1],
                  np.diff(best,axis=1,prepend=best[:,:1])/p[:,:1]],-1)
    x=np.concatenate([obs[:,:T],state],axis=2)
    valid=rec[:,:T] & (np.arange(T)>0)
    gain=sign*(best[:,T:]-best[:,:T])>.01*best[:,:T]
    hazard=~ok[:,1:]
    gates={"first":first,"stall":stall,"budget":np.full(n,T)}
    for title,y,mask in (("value",gain,valid),("unsafe",hazard,valid&ok[:,:T])):
        for view,num in zip(DEPTH,(11,16,x.shape[-1])):
            prob=predict(x[:,:,:num],y,mask,fold,radio)
            if title=="value":
                gate=halt((prob<.5)&found[:,:T])
                gates[view]=gate
            for k in np.unique(task):
                m=mask & (test&(task==k))[:,None]
                if not m.any():
                    continue
                # Same-time pairs avoid classifying only how late a state is.
                mass,correct=0,0.
                for j in range(1,T):
                    u=m[:,j]
                    a=auc(y[u,j],prob[u,j])
                    if a is not None:
                        weight=y[u,j].sum()*(~y[u,j]).sum()
                        mass+=weight
                        correct+=weight*a
                probes.append(dict(task=k,seed=seed,view=view,label=title,n=m.sum(),
                    positives=y[m].sum(),auc=auc(y[m],prob[m]),same=correct/mass if mass else None,
                    brier=np.mean((prob[m]-y[m])**2)))
    for label,stopped in gates.items():
        # This is a failure if a successful configuration is lost by returning early.
        assert np.array_equal(found[i,stopped],found[:,-1])
        delivered=best[i,stopped]
        accepted=rec[i,stopped]
        error=np.divide(sign*(best[:,-1]-delivered),best[:,-1],out=np.zeros(n),where=accepted)
        assert error[accepted].min()>=-1.e-12
        for k in np.unique(task):
            m=test&(task==k)
            use=m&accepted
            won=m&found[:,-1]
            pred=(label in DEPTH)
            decisions=stopped+(stopped<T)*pred
            fixed=None
            if rec[m,0].all():
                regrets=sign*(best[m,-1:]-best[m])/best[m,-1:]
                fixed=100*cost_match(stopped[m],regrets).mean()
            stats.append(dict(task=k,seed=seed,rule=label,n=m.sum(),success=won.sum(),feasible=use.sum(),
                avg_calls=(stopped[m]+1).mean(),net_steps=decisions[m].mean(),median_calls=median(stopped[m]+1),
                avg_regret=100*error[use].mean(),fixed_regret=fixed,median_regret=100*median(error[use]),
                over1=(error[use]>.01).sum(),over5=(error[use]>.05).sum(),
                exact=(error[use]<=1.e-8).sum(),median_improvement=median(
                    100*sign*(delivered[use]/p[use,0]-1))))
        for j in i[test]:
            raw.append(dict(task=task[j],seed=seed,graph=graph[j],case=case[j],fold=fold[j],
                rule=label,stop=stopped[j],return_at=pick[j,stopped[j]],first_success=first[j] if success[j].any() else -1,
                best_at=pick[j,-1],start=p[j,0],end=p[j,-1],last_ok=int(ok[j,-1]),
                last_success=int(success[j,-1]),returned=delivered[j] if accepted[j] else None,
                regret=error[j] if accepted[j] else None))
    for k in np.unique(task):
        m=test&(task==k)
        for j in range(T+1):
            seen=m&rec[:,j]
            gap=sign*(best[seen,-1]-best[seen,j])/best[seen,-1]
            curves.append(dict(task=k,seed=seed,t=j,n=m.sum(),last_ok=ok[m,j].sum(),
                last_success=success[m,j].sum(),success=found[m,j].sum(),best_ok=seen.sum(),
                best_at=(pick[m,-1]==j).sum(),median_regret=100*median(gap) if seen.any() else None,
                avg_regret=100*gap.mean() if seen.any() else None,
                over1=(gap>.01).sum(),median_improvement=median(100*sign*(best[seen,j]/p[seen,0]-1))))
    if not radio:
        branch_probe(rows,seed,x[:,0],best[:,-1],fold,actions)


def branch_probe(rows,seed,x,base,fold,actions):
    # T0 fork: compare full / scaled / exchanged with best verified return on each branch.
    paths={}
    for source in ("linear","micro"):
        for f in (FORK/source).glob("*.json"):
            obj=read(f)
            meta=[v for v in obj["rows"] if v["t"]==1 and v["seed"]==seed]
            with np.load(FORK/"free"/f.with_suffix(".npz").name) as fp:
                tracks=dict(fp)
            for r in meta:
                if r["task"].startswith("L-function"):
                    continue
                track=tracks[f"{r['block']}/{seed}/1/track"][:,r["row"]]
                paths[r["case"]]=np.where(track[...,1]>0,track[...,0],np.inf).min(-1)
    task=np.array([r[0] for r in rows])
    starts=np.array([r[4][0] if r[5][0] else np.inf for r in rows])
    values=np.minimum(np.array([paths[r[2]] for r in rows]),starts[:,None])
    # Include the unchanged starting graph where it is valid.
    reference=np.where([r[5].any() for r in rows],base,np.inf)
    for title,a,b in (("shrink",reference,values[:,seed]),
                      ("redirect",values[:,seed],values[:,1-seed])):
        valid=np.isfinite(a)&np.isfinite(b)
        better=b<a*(1.-1.e-8)
        for view,num in zip(DEPTH,(11,16,x.shape[-1])):
            # The probe sees only the original policy state, not alternative scores.
            pr=predict(x[:,None,:num],better[:,None],valid[:,None],fold,False)[:,0]
            for k in np.unique(task):
                m=valid&(task==k)
                actions.append(dict(task=k,seed=seed,choice=title,view=view,n=(task==k).sum(),
                    common=m.sum(),better=better[m].sum(),beats_one=(b[m]<.99*a[m]).sum(),
                    worse=(b[m]>1.00000001*a[m]).sum(),auc=auc(better[m],pr[m]),
                    none_to_ok=((task==k)&~np.isfinite(a)&np.isfinite(b)).sum(),
                    ok_to_none=((task==k)&np.isfinite(a)&~np.isfinite(b)).sum()))


def audit(raw):
    historical=Path("archive/genfp_service_stress_20261216/micro_synthetic/delivery.csv")
    with historical.open(encoding="utf-8-sig") as f:
        old={(r["method"],r["case"]):r for r in csv.DictReader(f)
             if r["selection"]=="best" and r["cut"]=="full"}
    checked=0
    for row in raw:
        if row["rule"]!="budget" or not row["task"].startswith("M-"):
            continue
        ref=old["shared"+str(row["seed"]),row["case"]]
        assert int(ref["at"] or "-1")==row["best_at"]
        if ref["cost"]:
            np.testing.assert_allclose(row["returned"],float(ref["cost"]),atol=1e-8,rtol=1e-8)
        else:
            assert row["returned"] is None
        checked+=1
    assert checked==1294
    return checked


if __name__=="__main__":
    stats,probes,curves,raw,actions=[],[],[],[],[]
    for (family,seed),data in records().items():
        n=len(data)
        assert n==(1152 if family=="radio" else 775)
        score(data,seed,family=="radio",stats,probes,curves,raw,actions)
    verified=audit(raw)
    files={}
    for name,values in (("delivery",stats),("readouts",probes),("prefix",curves),("paths",raw),
                        ("alternatives",actions)):
        file=ROOT/(name+".csv")
        save(file,values)
        files[name]=digest(file)
    (ROOT/"summary.json").write_text(json.dumps(dict(script=digest(Path(__file__)), files=files,
        micro_verified=verified,
        protocol=digest(PROTOCOL)),indent=2))
    print("verified",len(raw),"delivery rows",len(probes),"probes")

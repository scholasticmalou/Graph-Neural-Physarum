"""Companion: expected onset rank, evaluated exclusively on the sealed histories."""
import sys
from pathlib import Path
import numpy as np
from p2_suffix import (T, TOL, DELTA, EPS, SCALE, ROOT, EVENTS, SIGN, SCHEMES, TEST,
                       sha, read, write, rows, table, suffix, validate)
from p2_suffix_rank import data, panel

COMPANION = ROOT/"experiments/protocols/GENFP_MICRO_SUFFIX_COMPANION_2026-12-15.md"
ETA=np.log1p(TOL/.1)
FORMS=("hard_time","exp_time","tol_time")


def onset(r,e,form):
    """Score and exact output derivatives on nonnegative log-deficit traces."""
    validate(r,e)
    if form not in FORMS or r.ndim!=2 or r.shape[1]!=T:
        raise ValueError("invalid suffix contract")
    m,s=suffix(r)
    if form=="hard_time":
        g=(m==0.).astype(float)
    elif form=="exp_time":
        g=np.exp(-s/DELTA)
        speed=g/DELTA
    else:
        g=ETA/(ETA+s)
        speed=g*g/ETA
    pi=np.diff(g,axis=1,prepend=0.,append=1.)
    assert pi.min()>=-1.e-14 and np.all(abs(pi.sum(1)-1.)<1.e-14)
    n=np.arange(T,0,-1)
    avg=e[:,::-1].cumsum(1)[:,::-1]/n
    frac=np.exp(-np.logaddexp(0.,-avg))
    L=np.column_stack([np.arange(T)+frac,T+r.mean(1)/(1.+r.mean(1))])
    diff=np.diff(L,axis=1)
    assert (diff>0).all()
    score=(pi*L).sum(1)
    np.testing.assert_allclose(score,L[:,-1]-(g*diff).sum(1),atol=1.e-13,rtol=0.)
    eff_grad=(pi[:,:-1]*frac*(1-frac)/n).cumsum(1)
    if form=="hard_time":
        return score,None,eff_grad
    # S_i has derivative exp((rho_j-S_i)/epsilon) for j>=i.
    jac=np.exp(np.where(np.triu(np.ones((T,T),bool))[None],
                       (r[:,None,:]-s[:,:,None])/EPS,-np.inf))
    rgrad=((diff*speed)[:,:,None]*jac).sum(1)+pi[:,-1:]/(T*(1.+r.mean(1,keepdims=True))**2)
    assert (rgrad>=0.).all() and (eff_grad>=-1.e-14).all()
    return score,rgrad,eff_grad


def describe(x):
    if len(x)==0:
        return {"n":0}
    v=np.asarray(x)
    return dict(n=int(v.size),mean=float(v.mean()),median=float(np.median(v)),
            q05=float(np.quantile(v,.05)),q95=float(np.quantile(v,.95)),max=float(v.max()),min=float(v.min()))


def stats(rho,grad,effgrad):
    # Loss units are one onset step; also give the scale-free ratio of deficit and power sensitivities.
    active=rho>0
    v=grad[active]
    per=effgrad.sum(1)
    pos=per>1.e-12
    ratio=((grad*active).sum(1)[pos]/per[pos])
    return dict(active=describe(v),all=describe(grad),log_power=describe(per),weak_eff=int((~pos).sum()),
             ratio=describe(ratio),over100=int((v>100*SCALE/T).sum()),below001=int((v<.01*SCALE/T).sum()),
             near=describe(grad[(rho>0)&(rho<DELTA)]),severe=describe(grad[rho>=DELTA]))


def key(v,arm):
    return (v["split"],v["side"],int(v["seed"]),int(v["index"]),v["graph"],arm)


def report(b):
    summary={}
    for k in FORMS:
        det=np.array([v[k] for v in b])
        old=np.array([float(v["old"]) for v in b])
        graphs=sorted({r["graph"] for r in b})
        u={g:j for j,g in enumerate(graphs)}
        ids=np.array([u[r["graph"]] for r in b])
        ok=det>SIGN
        n=len(graphs)
        boot=np.random.default_rng(1214).multinomial(n,[1/n]*n,5000)
        frac=(boot@np.bincount(ids[ok],minlength=n))/(boot@np.bincount(ids,minlength=n))
        summary[k]=dict(n=len(b),graphs=n,win=int(ok.sum()),ties=int((abs(det)<=SIGN).sum()),
                   flipped=int(((old>SIGN)&~ok).sum()),gain=int(((old<=SIGN)&ok).sum()),
                   delta=describe(det),ci=np.quantile(frac,[.025,.975]).tolist())
    return summary


def run(dest):
    assert sha(COMPANION)=="51af9d35019f0b41e2fefc64e59ff14ea20c3e5bec9bbfea173eda8920356edc"
    prior=dest.parent/"rank"
    rank=read(prior/"rank.json")
    for k,h in rank["files"].items():
        assert sha(prior/k)==h
    frozen=data()
    records={(*idx,a):r for idx,block in frozen.items() for a,r in block.items()}
    keys=list(records)
    lookup={v:i for i,v in enumerate(keys)}
    r,e=[np.stack([getattr(records[v],k) for v in keys]) for k in ("rho","energy")]
    scores={}
    vjps={}
    gradient=[]
    for form in FORMS:
        values,rg,eg=onset(r,e,form)
        scores[form]=values
        if rg is None:
            continue
        for cohort in ("event","D","N","M","equal_D","equal_N","equal_M"):
            for arm in ("h","sq0","hl","sql","all"):
                mask=[panel(v[0],v[1])==cohort and (v[-1]==arm or arm=="all") for v in keys]
                vjps[form+"/"+cohort+"/"+arm]=stats(r[mask],rg[mask],eg[mask])
        for i,k in enumerate(keys):
            if k[0] not in EVENTS or k[-1] not in ("h","sq0","hl","sql"):
                continue
            active=r[i]>0
            gradient.append(dict(split=k[0],seed=k[2],index=k[3],graph=k[4],arm=k[-1],form=form,
                  n=int(active.sum()),grad_peak=float(np.max(rg[i]*active)),grad_total=float((rg[i]*active).sum()),
                  eff_grad=float(eg[i].sum()),score=values[i]))
    safe=~r.any(1)
    for v in scores.values():
        np.testing.assert_allclose(v[safe],1./(1+np.exp(-e[safe].mean(1))),atol=2.e-15,rtol=0.)
    delay_rows=list(rows(prior/"delays.csv"))
    orig=np.array([lookup[key(v,v["arm"])] for v in delay_rows])
    later=r[orig].copy()
    for q,w in zip(later,delay_rows,strict=True):
        ix=int(w["first"])-1
        q[ix:ix+int((q[ix:]>0).argmax())]=1.e-6
    delay={}
    for k,v in scores.items():
        diff=onset(later,e[orig],k)[0]-v[orig]
        assert diff.min()>=-SIGN
        delay[k]=dict(n=len(diff),higher=int((diff>SIGN).sum()),ties=int((abs(diff)<=SIGN).sum()))
    details=[]
    study={}
    for tablekey in ("losses","good","stress"):
        buckets={}
        for item in rows(prior/(tablekey+".csv")):
            lhs,rhs=(item["prefer"],item["other"]) if tablekey=="stress" else (item["ref"],item["learn"])
            if tablekey=="good" and item["preferred"]==rhs:
                lhs,rhs=rhs,lhs
            i,j=lookup[key(item,lhs)],lookup[key(item,rhs)]
            first,second=records[keys[i]],records[keys[j]]
            assert abs((second.values["old"]-first.values["old"])-float(item["old"]))<SIGN
            a={k:v[j]-v[i] for k,v in scores.items()}
            col=item["case"] if tablekey=="stress" else (item["ref"] if tablekey=="losses" else "both")
            b=dict(group=tablekey,case=col,part=item["part"],seed=item["seed"],index=item["index"],
                   split=item["split"],graph=item["graph"],preferred=lhs,other=rhs,stay_a=first.stay,
                   stay_b=second.stay,old=item["old"],**a)
            if tablekey!="stress":
                details.append(b)
            for kk in (item["part"],"all"):
                buckets.setdefault(tablekey+"/"+col+"/"+kk,[]).append(b)
            if item["part"]=="event" and tablekey!="stress":
                buckets.setdefault(tablekey+"/"+col+"/seed"+item["seed"],[]).append(b)
        study.update({k:report(b) for k,b in buckets.items()})
    dest.mkdir(exist_ok=False)
    table(dest/"ordered.csv",details)
    table(dest/"sensitivity.csv",gradient)
    write(dest/"timing.json",dict(groups=study,grad=vjps,delay=delay,eta=ETA,
            files={p.name:sha(p) for p in dest.glob("*.csv")},code=sha(Path(__file__)),
            source=sha(prior/"rank.json"),rules=sha(COMPANION)))
    for k in ("losses/h/event","losses/sq0/event","good/both/event","good/both/D",
              "good/both/N","stress/deep/event","stress/relapse/event","stress/never/event"):
        print(k,[(a,v["n"],v["win"],v["ties"],v["flipped"]) for a,v in study[k].items()])
    print("delay",delay)
    for f in FORMS[1:]:
        print(f,vjps[f+"/event/all"])


if __name__=="__main__":
    run(Path(sys.argv[1]))

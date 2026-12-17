"""Post-hoc X5b: separate finite ranking, forced updates, and common-mode motion."""
from pathlib import Path
import csv
import sys

import numpy as np

from p2_passive_stats import (LAB, ARCH, HERE, JOBS, STEM, read, sha, table, dump,
                              open_job, history, TOL, NAMES)


ROOT=HERE.parents[2]


def common(v):
    rms2=np.mean(v*v,axis=-1)
    assert (rms2>0).all()
    return v.mean(-1)**2/rms2


def uniform(v):
    return ((v<0).all(-1)|(v>0).all(-1))


def choices(label,one,measured,base):
    cost=one["time"]
    ok=one["ok"]
    idx=np.arange(len(cost))[:,None]
    negative,positive=cost[:,1:16],cost[:,16:]
    lower=np.arange(1,16)[None,:]
    upper=lower+15
    slope=measured["analytic"]
    nonzero=abs(slope)>TOL
    ad=np.where(nonzero,np.where(slope>0,lower,upper),0)
    opp=np.where(nonzero,np.where(slope>0,upper,lower),0)
    # Keep the origin on a tie; these are independent look-backs at already evaluated actions.
    sec=np.where(abs(measured["finite"])>TOL,np.where(negative<positive,lower,upper),0)
    keep=np.where(cost[idx,sec]<cost[:,:1]-TOL,sec,0)
    preferred=np.where(keep>15,1,np.where(keep>0,-1,0))
    k=np.asarray(base["key"])
    first,stay,held=history(ok)
    earlier=(ok[:,0].any(1)&~held[:,0]&(k[:,1]>=0))
    at_least=held & (first<=first[:,:1])
    z=ok[:,0,-1:]
    result=[]
    for method,pick in (("local",ad),("reverse",opp),("two_sides",sec),("with_hold",keep)):
        value=cost[idx,pick]
        terminal=ok[idx,pick,-1]
        protects=held[idx,pick]
        missed=z&~terminal
        loss=held[:,:1]&~protects
        result.append(dict(label=label,method=method,n=pick.size,no_change=int((pick==0).sum()),
              drop=(value-cost[:,:1]).mean(),gains=(terminal&~z).sum(),losses=missed.sum(),
              hold_gain=(protects&~held[:,:1]).sum(),hold_loss=loss.sum(),
              later=(stay[idx,pick]>stay[:,:1]).sum(),earlier=(stay[idx,pick]<stay[:,:1]).sum(),
              loser_score_down=(missed&(value<cost[:,:1]-TOL)).sum(),
              held_loss_score_down=(loss&(value<cost[:,:1]-TOL)).sum(),
              loser_reverse_better=(missed&(cost[idx,opp]<value-TOL)).sum(),
              held_loss_reverse_better=(loss&(cost[idx,opp]<value-TOL)).sum(),
              both_failed=(missed&~ok[idx,opp,-1]).sum()))
    rank=[]
    g=measured["analytic"]
    d=measured["finite"]
    for name,arr in (("time",cost),("old",one["old"]),("local",np.c_[np.zeros(len(g)),-g,g]),
                     ("secant",np.c_[np.zeros(len(g)),-d,d])):
        selected=arr.argmin(1)
        ix=idx[:,0]
        chosen=np.where(arr[ix,selected]<arr[:,0]-TOL,selected,0)
        win=held[ix,chosen]
        end=ok[ix,chosen,-1]
        rank.append(dict(label=label,objective=name,n=len(cost),loss_before=earlier.sum(),
             can=(earlier & held.any(1)).sum(),can_without_delay=(earlier&at_least.any(1)).sum(),
             recover=(earlier&win).sum(),without_delay=(earlier&at_least[ix,chosen]).sum(),
             held_gain=(win&~held[:,0]).sum(),held_loss=(~win&held[:,0]).sum(),
             ok_gain=(~z[:,0]&end).sum(),ok_loss=(z[:,0]&~end).sum(),
             saved_steps=(stay[:,0]-stay[ix,chosen]).sum(),unchanged=(chosen==0).sum()))
    return result,rank,preferred


def geometry(label,census,head,preferred,original):
    idx=head["ids"][:,0]
    x=census["clean_design"]
    design=x[idx].reshape(192,120,17)
    assert (design[:,:,-1]==1.).all()
    centered=x[:,:,:-1].reshape(-1,16)
    centered=centered-centered.mean(axis=0)
    u,s,v=np.linalg.svd(centered,full_matrices=False)
    assert s[-1]>s[0]*1.e-10
    def projection(t):
        r=t.flatten().astype(float)
        r-=r.mean()
        return np.sum((u.T@r)**2)/(r@r)
    stat=dict(label=label,rank=len(s),s_max=s[0],s_min=s[-1],
        analytical=projection(head["analytic"]),secant=projection(head["finite"]),
        sign=projection(np.sign(head["finite"])),preferred=projection(preferred))
    pos=preferred[idx].reshape(192,120)
    history0=read(ROOT/"archive/micro_factors_20261215"/("p_"+label)/"history.json")
    records=[]
    z=head["finite"][idx].reshape(192,120)
    for rule,mode in (("time","gradient"),("time","unit"),("time","secant"),("time","secant_unit"),
                      ("time","adam0"),("old","gradient"),("old","adam0")):
        obs=None
        if mode in NAMES and rule=="time":
            j=NAMES.index(mode)
            vector=head["direction"][:,j]
            obs=head["dose"][:,0,j,0].reshape(192,120)-.5
        else:
            grad=census["clean_"+rule+"_param"][idx].mean(1)
            norm=np.linalg.norm(grad,axis=1)
            if rule=="old":
                np.testing.assert_allclose(norm[0],history0[0]["grad"],atol=1.e-7,rtol=1.e-6)
            clip=grad*np.minimum(1.,1./(norm+1.e-6))[:,None]
            vector= -clip/(1.e-8+abs(clip)) if mode=="adam0" else -grad
        linear=np.einsum("bnf,bf->bn",design,vector)/4
        no_bias=linear-vector[:,16:]/4
        measures=dict(common=common(linear),uniform=uniform(linear),residual=common(no_bias),
            no_bias_uniform=uniform(no_bias),higher=(linear>0).mean(-1),
            mixed=(z.max(-1)>TOL)&(z.min(-1)<-TOL),
            strict=(pos.max(-1)>0)&(pos.min(-1)<0),
            majority=np.maximum((pos>0).sum(-1),(pos<0).sum(-1)),
            active=(pos!=0).sum(-1))
        if obs is not None:
            measures.update(real_common=common(obs),real_uniform=uniform(obs),
                            agree=((np.sign(obs)==pos)&(pos!=0)).sum(-1))
        for i in range(192):
            r=dict(label=label,loss=rule,mode=mode,batch=i,real_common=None,real_uniform=None,agree=None)
            for k,array in measures.items():
                r[k]=float(array[i]) if "common" in k or k in ("residual","higher") else int(array[i])
            records.append(r)
    state=[]
    for typ in ("all","risk","safe"):
        ref=[r for r in original if r["seed"]==label[-1] and (typ=="all" or
           (r["split"].startswith("event_") and r["ok"]==r["good_s"]=="1" and
           r["good_f"]==("0" if typ=="risk" else "1")))]
        diff=np.array([float(r["p_"+label[:-1]])-.5 for r in ref])
        state.append(dict(label=label,group=typ,n=len(ref),mean=diff.mean()+.5,
                          common=common(diff),higher=(diff>0.).sum()))
    return records,stat,state

def main(dest):
    check=read(LAB/"verified.json")
    assert check["jobs"]==sha(LAB/"b_done.json") and check["code"]==sha(HERE/"p2_passive_verify.py")
    prior=ROOT/"archive/micro_factors_20261215"
    assert sha(prior/"readout.csv")==read(prior/"finished.json")["readout"]
    with (prior/"readout.csv").open(encoding="utf8",newline="") as fp:
        prev=list(csv.DictReader(fp))
    assert len(prev)==5970
    shift=[]; rank=[]; detail=[]; features=[]; later=[]
    for label in JOBS:
        with np.load(LAB/("census_"+label+".npz")) as z:
            c={k:z[k] for k in z.files}
        raw,head,ledger=open_job(label,{k:v["sha"] for k,v in check["results"][label].items()})
        a,b,preference=choices(label,raw,head,c)
        shift.extend(a)
        rank.extend(b)
        d,f,l=geometry(label,c,head,preference,prev)
        detail.extend(d)
        features.append(f)
        later.extend(l)
    report=[]
    for k in (*JOBS,"all"):
        for rule,method in sorted({(r["loss"],r["mode"]) for r in detail}):
            rr=[r for r in detail if r["mode"]==method and r["loss"]==rule and k in (r["label"],"all")]
            col=lambda q:np.array([v[q] for v in rr])
            item=dict(label=k,loss=rule,mode=method,n=len(rr),mixed=col("mixed").sum(),
                    strict=col("strict").sum(),uniform=col("uniform").sum(),common=col("common").mean(),
                    median= np.median(col("common")),remove_bias=col("residual").mean(),
                    no_bias_uniform=col("no_bias_uniform").sum(),same=None,actual=None,
                    mixed_and_same=None,best_constant=None,agree=None)
            if rr[0]["real_common"] is not None:
                item.update(same=col("real_uniform").sum(),actual=col("real_common").mean(),
                            mixed_and_same=(col("real_uniform")*col("strict")).sum(),
                            best_constant=col("majority").sum()/col("active").sum(),
                            agree=col("agree").sum()/col("active").sum())
            report.append(item)
            if k=="all":
                print(item)
    dest.mkdir(exist_ok=False)
    for k,v in (("CHOICE",shift),("RANK",rank),("KERNEL",report),("MODES",detail),
                ("SPAN",features),("READOUT",later)):
        table(dest,k,v)
    dump(dest/(STEM+"_VERIFY.json"),dict(raw=check,source=sha(LAB/"verified.json"),
               previous=sha(prior/"readout.csv"),code=sha(Path(__file__))))


if __name__=="__main__":
    main(Path(sys.argv[1]))

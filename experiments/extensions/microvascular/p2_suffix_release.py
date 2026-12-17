"""Build compact, reproducible X4a tables from the read-only receipts."""
from collections import Counter
from pathlib import Path
import shutil
import sys
import numpy as np
from p2_suffix import (ROOT, T, DELTA, EPS, SCALE, SIGN, EVENTS, TEST, lock, read, rows,
                       table, sha, packet, write, suffix, X3, PAIRS)
from p2_suffix_rank import data
from p2_suffix_timing import onset,FORMS

NAME="GENFP_MICRO_SUFFIX_2026-12-15"


def run(src,dest):
    lock()
    doc=read(src/"rank/rank.json")
    timing=read(src/"timing/timing.json")
    audit=read(src/"check/audit.json")
    for directory,stamp in (("rank","rank.json"),("work","work.json"),("timing","timing.json")):
        assert sha(src/directory/stamp)==audit["prior"][stamp]
        s=read(src/directory/stamp)
        assert all(sha(src/directory/p)==v for p,v in s["files"].items())
    assert all(sha(src/"check"/p)==v for p,v in audit["files"].items())
    dest.mkdir(exist_ok=False)
    def file(label,suffix=".csv"):
        return dest/(NAME+"_"+label+suffix)
    for part,label in (("rank/rank.json","RANK"),("work/work.json","POWER"),
            ("timing/timing.json","TIME"),("check/audit.json","CHECK"),
            ("rank/groups.csv","GROUPS"),("rank/good.csv","DEEP"),
            ("check/counterexamples.csv","CONFLICTS"),("check/challenges.csv","CASES"),
            ("timing/ordered.csv","PAIRED"),("work/work.csv","FORECAST")):
        shutil.copyfile(src/part,file(label,Path(part).suffix))
    outcome=[]
    for rule in (*doc["primary"]["h"]["score"],*FORMS):
        time=rule in FORMS
        h,sq,good=[(timing["groups"][key][rule] if time else baseline["score"][rule])
             for key,baseline in (("losses/h/event",doc["primary"]["h"]),
                                  ("losses/sq0/event",doc["primary"]["sq0"]),
                                  ("good/both/event",doc["deep"]["closed"]))]
        extra=[]
        for lab in ("relapse","deep","never"):
            extra.append((timing["groups"]["stress/"+lab+"/event"][rule] if time
                    else doc["stress"][lab+"/event"]["score"][rule])["win"])
        outcome.append(dict(rule=rule,h40=h["win"],sq64=sq["win"],good23=good["win"],
                       new_harms=good.get("flipped",good.get("hurt")),relapse2763=extra[0],
                       deep1016=extra[1],never86=extra[2]))
    table(file("SCORES"),outcome)
    cases=list(rows(file("CASES")))
    ids={(v["split"],v["seed"],v["index"]) for v in cases}
    impossible=[v for v in cases if float(v["max_high"])<=SIGN]
    assert len(ids)==72 and len(impossible)==14
    # Independently collect a diagnostic restricted to non-primary combinations.
    unpaired=[]
    nonprimary=Counter()
    for v in rows(src/"rank/stress.csv"):
        if v["part"]!="event" or any({v["prefer"],v["other"]}==set(p) for p in PAIRS):
            continue
        nonprimary[v["case"]]+=1
    for case in ("relapse","deep","never"):
        lost=sum(1 for v in rows(file("CONFLICTS")) if v["case"]==case and
                 not any({v["prefer"],v["other"]}==set(p) for p in PAIRS))
        unpaired.append(dict(case=case,n=nonprimary[case],tol_win=nonprimary[case]-lost))
    table(file("OTHER"),unpaired)
    trajectory=[]
    for arm in ("sq0","sql"):
        with packet("event_ood_42",0,X3,arm) as (z,meta):
            q=z["D_Q"][:,19]
            req=z["D_qmin"][19]
            short=z["D_cap_deficit"][:,19]
            power=z["D_power"][:,19]
            m=np.where(z["D_tgt"][19],(abs(q)-req)/np.maximum(req,.1),np.inf).min(-1)
            rho=np.log1p(((short-1.e-6).clip(min=0)/np.maximum(req,.1)).max(-1))
            mx,sm=suffix(rho)
            for t in range(16):
                trajectory.append(dict(arm=arm,graph=meta["keys"][19],step=t,margin=m[t],gap=short[t].max(),
                      power=power[t],rho=rho[t],max=mx[t],smooth=sm[t],eligible=int(mx[t]==0)))
    table(file("CASE19"),trajectory)
    pred=[{k:v[k] for k in ("part","source","index","seed","t","actual","raw","correct","kept","cert")}
          for v in rows(src/"work/decisions.csv") if v["contrast"]=="xy" and v["side"]=="N" and v["part"] in TEST]
    assert len(pred)==3600
    table(file("N"),pred)
    frozen=data()
    primary=[(idx,a,r) for idx,b in frozen.items() if idx[0] in EVENTS
                      for a,r in b.items() if a in ("h","hl","sq0","sql")]
    r=np.stack([q.rho for _,_,q in primary])
    e=np.stack([q.energy for _,_,q in primary])
    act=r>0
    grad={"old":np.full_like(r,SCALE/T)}
    s=suffix(r)[1]
    jac=np.exp(np.where(np.triu(np.ones((T,T),bool))[None],
                    (r[:,None,:]-s[:,:,None])/EPS,-np.inf))
    sm=(SCALE-np.exp(-s/DELTA)*np.minimum(0.,e)/DELTA)/T
    grad["smooth_gate"]=(sm[:,:,None]*jac).sum(1)
    for k in FORMS[1:]:
        grad[k]=onset(r,e,k)[1]
    weights={}
    for k,v in grad.items():
        d=np.sort(v[act])[::-1]
        c=d.cumsum()/d.sum()
        np.testing.assert_allclose(c[int(np.ceil(len(c)*.01))-1],
                   audit["sensitivity"][k+"/primary"]["top1pct"],atol=1.e-12)
        weights[k]=c
    table(file("CONCENTRATION"),[dict(rank=i+1,**{k:x[i] for k,x in weights.items()}) for i in range(len(d))])
    peaks=[]
    for j,t in zip(*np.where(act)):
        (split,b,seed,idx,graph),arm,_=primary[j]
        peaks.append(dict(split=split,index=idx,seed=seed,arm=arm,t=t+1,graph=graph,
                          rho=r[j,t],**{k:v[j,t] for k,v in grad.items()}))
    table(file("PEAKS"),sorted(peaks,key=lambda v:-v["tol_time"])[:50])
    numbers={"cases":len(cases),"unique_event_seed":len(ids),"graphs":len({q["graph"] for q in cases}),
        "impossible":len(impossible),"impossible_graphs":len({q["graph"] for q in impossible}),
        "impossible_events":len({(q["split"],q["index"],q["seed"]) for q in impossible})}
    print(numbers,unpaired)
    write(dest/(NAME+".json"),dict(overview=outcome,nonprimary=unpaired,counts=numbers,
        artifacts={p.name:sha(p) for p in dest.glob(NAME+"_*")},script=sha(Path(__file__))))


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))

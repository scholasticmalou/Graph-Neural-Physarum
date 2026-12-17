"""One-step synthetic attribution. Freeze the executed trajectory; never deploy these alternatives."""
from pathlib import Path
from multiprocessing import get_context
from time import perf_counter
import json
import csv

import numpy as np
import torch

from p2_assess import (ROOT, DIR, SPLITS, EVENTS, load, old, state, original, signature,
                       read, save, sha, topology, flow_boundary, meter, solve, project, TOL)


def tv(v):
    return .5*v.abs().sum(1)


def lerp(x,y,amount):
    scale=amount/tv(y-x).clamp_min(1e-15)
    return x+scale[:,None]*(y-x)


@torch.no_grad()
def one(job):
    split,arm,s=job
    label=f"{split}_{arm}{s}"
    path=DIR/(label+".npz")
    assert sha(path)==source["files"][path.name]
    with np.load(path) as f:
        record=json.loads(str(f["meta"]))
        z={k:torch.from_numpy(f[k]) for k in f.files if k.startswith(("D_","N_"))}
    assert record["signature"]==source["signature"]
    m=load(arm,s)
    assert m.conditional and state(m.state_dict())==record["state"]
    g=old.data(pack,split.removeprefix("event_"))
    mask=None
    if split in EVENTS:
        g,mask=original.damaged(g,pack["thrombosis_events"][split.removeprefix("event_")])
    sides={"D":g}
    if mask is None:
        sides["N"]=flow_boundary(g,dict(Q=z["D_Q"][0]))
    rows=[]
    error=0.
    with meter() as count:
        for side,graph in sides.items():
            co=graph.coordinates()
            top=topology(graph)
            u,v=graph.edge_index.unbind(1)
            h=None
            x,flow,heads,short,power=[z[side+"_"+k] for k in ("x","Q","P","cap_deficit","power")]
            for t in range(15):
                dp=heads[t].gather(1,u)-heads[t].gather(1,v)
                sol=dict(P=heads[t],Q=flow[t],dP=dp.masked_fill(~graph.edge_mask,0.))
                act,h=m.decide(graph,top,co,x[t],sol,h)
                full=project(x[t],act,co)
                error=max(error,float((full-x[t+1]).abs().max()))
                assert error<1.e-10
                shared=m.core.readout.base(h).squeeze(-1)
                shared_score=(3*shared.tanh()).masked_fill(~graph.edge_mask,0.)
                alt=project(x[t],shared_score,co)
                actual=x[t+1]
                step=tv(actual-x[t])
                base=tv(alt-x[t])
                assert (torch.minimum(step,base)>1.e-14).all()
                bigger=step>base
                match=lerp(x[t],torch.where(bigger[:,None],actual,alt),torch.minimum(step,base))
                co.require_feasible(match)
                co.require_feasible(alt)
                torch.testing.assert_close(tv(match-x[t]),torch.minimum(step,base),atol=1.e-12,rtol=1.e-9)
                a=solve(graph,co,alt,mask)
                b=solve(graph,co,match,mask)
                actual_gap=short[t+1].amax(1)
                current=short[t].amax(1)
                alt_gap=a["max_cap_deficit"]
                adj_gap=b["max_cap_deficit"]
                eq_full=torch.where(bigger,adj_gap,actual_gap)
                eq_alt=torch.where(bigger,alt_gap,adj_gap)
                cost=old.physics.POWER_NW_PER_NL_MMHG_MIN
                p_alt=a["dissipation"]*cost
                p_match=b["dissipation"]*cost
                cos=torch.nn.functional.cosine_similarity(actual-x[t],alt-x[t],dim=1,eps=1e-15)
                for j,key in enumerate(record["keys"]):
                    rows.append(dict(split=split,graph=key,idx=j,seed=s,arm=arm,side=side,step=t+1,
                        current=float(current[j]),full=float(actual_gap[j]),off=float(alt_gap[j]),
                        full_matched=float(eq_full[j]),off_matched=float(eq_alt[j]),
                        power=float(power[t,j]),p_full=float(power[t+1,j]),p_off=float(p_alt[j]),
                        p_full_matched=float(p_match[j] if bigger[j] else power[t+1,j]),
                        p_off_matched=float(p_alt[j] if bigger[j] else p_match[j]),
                        movement=float(step[j]),off_movement=float(base[j]),cos=float(cos[j])))
    assert count["systems"]==2*len(rows) and state(m.state_dict())==record["state"]
    return rows,error,dict(count)


def summarize(rows):
    stats={}
    for arm in ("contrast","damage_cond"):
        for case in ("D","N","events"):
            block=[r for r in rows if r["arm"]==arm and
                   (case=="events" if r["split"] in EVENTS else r["side"]==case)]
            legal=[r for r in block if r["current"]<=TOL]
            broken=[r for r in legal if r["full"]>TOL]
            held=[r for r in legal if r["full"]<=TOL]
            before=[r for r in block if r["current"]>TOL]
            def num(b,k):
                return sum(v[k]<=TOL for v in b)
            def pair(b,x,y):
                return dict(n=len(b),full=num(b,x),off=num(b,y),
                         off_only=sum(v[x]>TOL>=v[y] for v in b),full_only=sum(v[y]>TOL>=v[x] for v in b))
            won=[r for r in held if r["off"]<=TOL]
            stats[arm+"/"+case]=dict(
                all=len(block),current_good=pair(legal,"full","off"),current_bad=pair(before,"full","off"),
                good_matched=pair(legal,"full_matched","off_matched"),
                missed_matched=pair(broken,"full_matched","off_matched"),
                fraction_bigger=sum(v["movement"]>v["off_movement"] for v in broken)/len(broken),
                cos_median=float(np.median([v["cos"] for v in broken])),
                p_delta_on_common=float(100*np.expm1(np.mean([np.log(v["p_off"]/v["p_full"]) for v in won]))))
    return stats


if __name__=="__main__":
    torch.set_num_threads(1)
    source=read(ROOT/"synthetic.json")
    assert signature()==source["signature"] and sha(ROOT/"synthetic.json")==read(ROOT/"verified.json")["source"]
    pack=old.archive()
    tic=perf_counter()
    jobs=[(t,a,s) for t in (*SPLITS[:2],*EVENTS) for a in ("contrast","damage_cond") for s in (0,1)]
    with get_context("fork").Pool(8) as pool:
        results=pool.map(one,jobs)
    rows=[x for r,_,_ in results for x in r]
    assert len(rows)==9540
    dest=ROOT/"same_state.csv"
    with dest.open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    stats=summarize(rows)
    save(ROOT/"same_state.json",dict(source=sha(ROOT/"synthetic.json"),script=sha(Path(__file__)),
        files=sha(dest),error=max(r[1] for r in results),costs=[r[2] for r in results],
        seconds=perf_counter()-tic,stats=stats))
    for k,v in stats.items():
        print(k,v["current_good"],v["missed_matched"],v["cos_median"])

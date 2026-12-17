"""C4-A paired, fixed-budget delivery. Outcome fields never enter unpaid probes."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .action_views import ROOT, PROTOCOL
from .report_c3 import save
from .stop_probe import ROOT as PREVIOUS, SCRIPT, FORK, auc, digest, logit, read


def best(cost, ok):
    return np.where(ok, cost, np.inf).min(axis=-1)


def accounts(history, feasible, track, t):
    """Each branch has times t,...,15. Buying both first moves displaces time 15."""
    assert t in (1,5) and track.shape==(2,len(history),16-t,3)
    prior = best(history[:,:t],feasible[:,:t])
    cost, ok = track[...,0], track[...,1].astype(bool)
    single = np.minimum(prior,best(cost,ok))
    both = np.minimum(prior,best(cost[:,:,0].T,ok[:,:,0].T))
    paid = np.minimum(both,best(cost[:,:,:-1],ok[:,:,:-1]))
    return prior,single,paid


def better(x, base):
    # The first feasible point outranks any failure, in either cost convention.
    return np.isfinite(x) & (~np.isfinite(base) |
                            (x < base-1e-8*np.abs(np.where(np.isfinite(base),base,0.))))


def greedy(track):
    a,b = track[:,:,0]
    good = a[:,1].astype(bool)
    alt = b[:,1].astype(bool)
    return (alt & (~good | (b[:,0]<a[:,0]))) | (~good & ~alt & (b[:,2]<a[:,2]))


def fold_id(graph):
    return int(sha256(graph.encode()).hexdigest()[:12],16)%5


def collect():
    sets = defaultdict(list)
    bills = defaultdict(Counter)
    pins = {}
    for path in sorted(ROOT.glob("*.npz")):
        name = path.stem
        radio = name in ("train","valid")
        meta = read(path.with_suffix(".json"))
        old = read(PREVIOUS/(name+".json"))
        assert digest(path)==meta["sha"] and digest(PROTOCOL)==meta["protocol"]
        assert digest(SCRIPT/"action_views.py")==meta["common"]
        assert digest(SCRIPT/("action_radio.py" if radio else "action_transport.py"))==meta["script"]
        assert all(old[k]==meta[k] for k in ("models","source","blocks"))
        if not radio:
            assert meta["free"]==digest(FORK/"free"/path.name)
        assert old["sha"]==digest(PREVIOUS/path.name)
        pins[name] = [meta["sha"],digest(path.with_suffix(".json")),old["sha"]]
        group = "wireless" if radio else "transport"
        bills[group].update(meta["bill"])
        bills[group]["seconds"] += meta["seconds"]
        with np.load(path) as data, np.load(PREVIOUS/path.name) as ref:
            for b in meta["blocks"]:
                for seed in (0,1):
                    key = f"{b['block']}/{seed}/"
                    p,ok = data[key+"p"],data[key+"ok"]
                    np.testing.assert_allclose(p,(-1 if radio else 1)*ref[key+"p"],rtol=1e-9,atol=1e-10)
                    np.testing.assert_array_equal(ok,ref[key+"ok"])
                    for t in (1,5):
                        root = key+str(t)+"/"
                        features = {k:data[root+k] for k in ("O","A","H","R","track","scale")}
                        np.testing.assert_allclose(features["O"],ref[key+"features"][:,t-1],atol=1e-8,rtol=1e-7)
                        for i,r in enumerate(b["items"]):
                            fold = int(name=="valid") if radio else fold_id(r["graph"])
                            data_i = [v[:,i] if k=="track" else v[i] for k,v in features.items()]
                            sets[group,seed,t].append((r["case"],r["graph"],r["task"],fold,p[i],ok[i],*data_i))
    assert len(pins)==18 and len(sets)==8
    return sets,bills,pins


def crossfit(x,y,fold,radio):
    pred = np.full(len(y),np.nan)
    for k in ([1] if radio else range(5)):
        mask = fold==k
        pred[mask] = logit(x[~mask],y[~mask],x[mask])
    assert np.isfinite(pred[fold==1 if radio else slice(None)]).all()
    return pred


def bootstrap(matrix, graph):
    """Column means, resampling whole base graphs; common support defined per column."""
    _,ix = np.unique(graph,return_inverse=True)
    n = ix.max()+1
    total = np.zeros((n,matrix.shape[1]))
    count = np.zeros_like(total)
    np.add.at(total,ix,np.nan_to_num(matrix))
    np.add.at(count,ix,np.isfinite(matrix))
    w = np.random.default_rng(417).multinomial(n,np.ones(n)/n,size=5000)
    den = w@count
    assert den.min()>0
    return np.percentile((w@total)/den,[2.5,97.5],axis=0)


def savings(cost,ref):
    valid = np.isfinite(cost)&np.isfinite(ref)
    out = np.full(len(cost),np.nan)
    out[valid] = 100*(ref[valid]-cost[valid])/np.abs(ref[valid])
    return out


def readouts(p,ok,track,prior,t,channels,fold,radio,single,paid):
    # No later prefix element or track field enters O/A/H/R.
    seen = np.isfinite(prior)
    old = np.where(seen,prior,0.)
    now = p[:,t-1]
    den = np.abs(p[:,0])
    prev = best(p[:,:max(1,t-1)],ok[:,:max(1,t-1)])
    state = np.stack([now/den,old/den,ok[:,t-1],now==old,seen,
                      (now-p[:,max(0,t-2)])/den,
                      (old-np.where(np.isfinite(prev),prev,0.))/den],1)
    assert np.isfinite(state).all()
    out = {}
    x = state
    for key,v in zip("OAHR",channels):
        x = np.concatenate([x,v],axis=1)
        out[key] = crossfit(x,better(single[1],single[0]),fold,radio)
    paid_obs = track[:,:,0].transpose(1,0,2).copy()
    paid_obs[:,:,0] /= den[:,None]
    out["P"] = crossfit(np.c_[x,paid_obs.reshape(len(p),-1)],better(paid[1],paid[0]),fold,radio)
    return out


def score(records,group,seed,t,tables):
    results,paths,events = tables
    radio = group=="wireless"
    assert len(records)==(1152 if radio else 775)
    case,graph,task,fold,p,ok,o,a,h,r,track,scale = [np.stack(v) for v in zip(*records)]
    track = track.transpose(1,0,2,3)
    prior,v,w = accounts(p,ok,track,t)
    prob = readouts(p,ok,track,prior,t,[o,a,h,r],fold,radio,v,w)
    early = greedy(track)
    base = best(p,ok)
    zero = np.zeros(len(p),bool)
    masks = {"own":zero,"swap":~zero,"best_one":v[1]<v[0],
             "hold2":zero,"swap2":~zero,"greedy2":early,"best_two":w[1]<w[0],
             **{k:q>.5 for k,q in prob.items()}}
    policies = {"raw":base}
    bought = {"hold2","swap2","greedy2","best_two","P"}
    for k,d in masks.items():
        b = w if k in bought else v
        policies[k] = np.where(d,b[1],b[0])
    test = fold==1 if radio else np.ones(len(p),bool)
    for i in np.flatnonzero(test):
        costs = {k:u[i] if np.isfinite(u[i]) else None for k,u in policies.items()}
        paths.append(dict(case=case[i],graph=graph[i],task=task[i],seed=seed,t=t,fold=fold[i],
            scale=scale[i],prior=prior[i] if np.isfinite(prior[i]) else None,
            greedy=int(early[i]),**{"prob_"+k:z[i] for k,z in prob.items()},**costs))
    for task_id in np.unique(task):
        m = (task==task_id)&test
        spec = dict(task=task_id,seed=seed,t=t,n=int(m.sum()),graphs=len(set(graph[m])))
        c,good = track[:,:,0,0],track[:,:,0,1].astype(bool)
        immediate = good.all(0)&(better(c[0],c[1])|better(c[1],c[0]))
        changed = better(v[0],v[1])|better(v[1],v[0])
        instant = np.where(early,c[1],c[0])
        other = np.where(early,c[0],c[1])
        assert not (instant[immediate]>other[immediate]).any()
        was_wrong = better(np.where(early,v[0],v[1]),np.where(early,v[1],v[0]))
        unprotected = best(track[...,0],track[...,1].astype(bool))
        suffixdiff = better(unprotected[0],unprotected[1])|better(unprotected[1],unprotected[0])
        events.append(dict(**spec,incumbent=np.isfinite(prior[m]).sum(),scaled=(scale[m]<1).sum(),
            wins=better(v[1],v[0])[m].sum(),loss=better(v[0],v[1])[m].sum(),
            tied=(~changed[m]).sum(),masked=(m&suffixdiff&~changed).sum(),
            neither=(~np.isfinite(v[:,m]).any(0)).sum(),
            different_now=(m&immediate).sum(),reversed=(m&immediate&was_wrong).sum(),
            immediate_tie_later=(m&immediate&~changed).sum(),
            greedy_wrong=(m&was_wrong).sum(),
            paid_can_beat=(m&better(w.min(0),v[0])).sum(),
            paid_must_lose=(m&better(v[0],w.min(0))).sum(),
            initial_cost=abs(p[m,0]).mean()))
        # Compare rules on common support against both fixed directions and the original policy.
        pending,columns = [],[]
        for k,u in policies.items():
            b = w if k in bought else v
            win = better(b[1],b[0])
            pred = prob.get(k)
            rec = dict(**spec,rule=k,selected=masks[k][m].sum() if k in masks else None,
                       auc=auc(win[m],pred[m]) if pred is not None else None,
                       feasible=np.isfinite(u[m]).sum(),wins=better(u,v[0])[m].sum(),
                       losses=better(v[0],u)[m].sum(),
                       over1=(savings(u,v[0])[m]>1).sum(),under1=(savings(u,v[0])[m]<-1).sum())
            for ref in ("own","swap","raw","O","R","hold2"):
                cost = policies[ref]
                gain = savings(u,cost)[m]
                rec[ref+"_n"] = np.isfinite(gain).sum()
                rec[ref+"_gain"] = np.nanmean(gain)
                rec[ref+"_plus"] = (np.isfinite(u[m])&~np.isfinite(cost[m])).sum()
                rec[ref+"_minus"] = (~np.isfinite(u[m])&np.isfinite(cost[m])).sum()
                columns.append(gain)
                pending.append((rec,ref))
            results.append(rec)
        for (rec,ref),(lo,hi) in zip(pending,bootstrap(np.stack(columns,1),graph[m]).T):
            rec[ref+"_lo"],rec[ref+"_hi"] = lo,hi


def main():
    datasets,bill,inputs = collect()
    tables = [],[],[]
    for (family,s,t),rows in datasets.items():
        score(rows,family,s,t,tables)
    files = {}
    for key,data in zip(("readouts","cases","actions"),tables):
        path = ROOT/(key+".csv")
        save(path,data)
        files[key] = digest(path)
    summary = dict(files=files,inputs=inputs,protocol=digest(PROTOCOL),bill=bill,
                   scripts={p.name:digest(p) for p in [Path(__file__),SCRIPT/"stop_probe.py",
                            SCRIPT/"action_views.py",SCRIPT/"action_radio.py",SCRIPT/"action_transport.py"]})
    (ROOT/"summary.json").write_text(json.dumps(summary,indent=2))
    print([len(q) for q in tables],dict(bill))


if __name__=="__main__":
    main()

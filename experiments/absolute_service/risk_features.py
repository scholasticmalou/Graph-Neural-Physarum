"""P1b: extract only information available before a frozen Sec move is executed."""
from collections import Counter
from pathlib import Path
import json
import math
import time
import numpy as np

from check_queries import ROOT, ARCHIVE, INDEX_SHA, TOL, panels, sha, read

DEST = ROOT / "archive/functional_hold_p1b_20261214"
PLAN = ROOT / "experiments/protocols/GENFP_FUNCTIONAL_HOLD_P1_2026-12-14.md"
P1A = ROOT / "archive/functional_hold_p1a_20261214"
TAGS = ("independent", "confirm", "final", "next", "holdout")
ARMS = ("00", "10", "01", "11")
TASKS = ("wide", "tight", "nominal")
COLS = ["min","p10","mean","tv_base","tv_actual","tv_c","dot","max_base","max_c","reverse",
        "pred_min","pred_p10","pred_mean","pred_kw_change"]
COLS += [f"{r}_{v}" for r in ("now1","now2","pred1","pred2")
         for v in ("current","trend","forecast","change","history")]


def dump(path, data):
    with path.open("x", encoding="utf-8") as fp:
        json.dump(data, fp, indent=1, allow_nan=False)


def gate():
    assert sha(PLAN)=="b36965f1bfe8f11b63dc76ebdbd9a9a8132a7473472c2ac467364f2c380db3d0"
    prior = P1A/"audit.json"
    if not prior.exists() or sha(prior)!="b8de3b10822bc03ac712dc07d1dc4cdf549f1dfd5a2abbe8ccc736792d31b448":
        prior = P1A/"lab_audit.json"
    assert sha(prior)=="b8de3b10822bc03ac712dc07d1dc4cdf549f1dfd5a2abbe8ccc736792d31b448"
    audit = read(prior)
    assert audit["summary"]==sha(P1A/"summary.json") and audit["P1b_eligible_by_seed"]==[True,True]
    assert read(P1A/"summary.json")["evaluated"]==INDEX_SHA
    return dict(plan=sha(PLAN), approval=sha(prior), inputs=INDEX_SHA, extractor=sha(Path(__file__)))


def select(x, arm):
    a = x.copy()
    assert arm in ARMS and a.shape[-1]==len(COLS)
    if arm[0]=="0":
        a[...,14:]=0.
    if arm[1]=="0":
        a[...,10:14]=0.
        a[...,24:]=0.
        for start in (14,19):
            a[...,start+2:start+4]=0.
    return a


def summary(v):
    u = np.sort(v)
    return u[0], np.quantile(u,.10), u.mean()


def build(now, prev, forecast, power, pred_power, x, base, actual):
    # base and actual are projected material allocations, not future hydraulic states.
    d,c = base-x,actual-base
    overlap = np.minimum(abs(d),abs(c))[d*c<0].sum()
    vec = [*summary(now),.5*abs(d).sum(),.5*abs(actual-x).sum(),.5*abs(c).sum(),
           d@c,abs(d).max(),abs(c).max(),overlap,*summary(forecast),pred_power/power-1]
    valid = prev is not None
    trend = now-prev if valid else np.zeros_like(now)
    rows = np.stack([now,trend,forecast,forecast-now,np.full_like(now,valid)],axis=-1)
    for rank in (now, forecast):
        for threshold in np.sort(rank)[:2]:
            # A tied block contributes its mean in every rank it occupies.
            vec.extend(np.sort(rows[rank==threshold],axis=0).mean(axis=0))
    assert len(vec)==len(COLS)
    return np.asarray(vec)


def features(z,t,i):
    m = z["target"][i]
    def current(k):
        return (z["start_room"][i] if k==0 else z["actual_room"][k-1,i])[m]
    now = current(t)
    if now.min() < -TOL:
        return None
    power = z["start_kw"][i] if t==0 else z["actual_kw"][t-1,i]
    assert power>0
    return build(now,current(t-1) if t else None,z["pred_room"][t,i,m],power,
                 z["pred_kw"][t,i],z["x"][t,i],z["base"][t,i],z["actual"][t,i])


def test():
    now = np.array([.3,.1,.1,.5])
    prev = np.array([.2,.1,.4,.2])
    pred = np.array([-.1,.4,.6,.5])
    x = np.array([.1,.25,.65])
    b,y = np.array([.2,.2,.6]),np.array([.15,.25,.6])
    state = build(now,prev,pred,100.,99.,x,b,y)
    idx = [2,3,0,1]
    perm = build(now[idx],prev[idx],pred[idx],100.,99.,x,b,y)
    np.testing.assert_array_equal(perm,state)
    np.testing.assert_allclose(state[14:19],[.1,-.15,.5,.4,1.])
    np.testing.assert_allclose(state[3:10],[.1,.05,.05,-.0075,.1,.05,.1])
    masked = build(now,prev,pred[::-1],100.,60.,x,b,y)
    for arm in ("00","10"):
        np.testing.assert_array_equal(select(masked,arm),select(state,arm))
    for arm in ("00","01"):
        assert not select(state,arm)[14:].any()
    assert not select(state,"10")[[16,17,21,22,*range(24,34)]].any()
    z = dict(start_room=now[None],target=np.ones((1,4),bool),start_kw=np.array([100.]),
             pred_room=pred[None,None],pred_kw=np.array([[99.]]),
             x=x[None,None],base=b[None,None],actual=y[None,None])
    first = features(z,0,0)
    assert not first[14:].reshape(4,5)[:,[1,4]].any()
    for t in range(3):
        if t:
            for k in ("pred_room","pred_kw","x","base","actual"):
                z[k]=np.repeat(z[k][:1],t+1,axis=0)
        z.update(actual_room=np.tile(now,(t+1,1,1)),actual_kw=np.full((t+1,1),100.),
                 base_room=np.tile(now,(t+1,1,1)),base_kw=np.full((t+1,1),100.))
        original = features(z,t,0)
        for k in ("base_room","base_kw","actual_room","actual_kw"):
            z[k][t:] = np.nan
        np.testing.assert_array_equal(original,features(z,t,0))


def extract():
    start = time.perf_counter()
    stamp = gate()
    test()
    tags, entries, vectors, outcomes = {},[],[],[]
    for panel in panels():
        tag = panel["tag"]
        assert tag in TAGS
        for key in panel["keys"]:
            assert tags.setdefault(key,tag)==tag
        for r in panel["rows"]:
            if r["arm"]!="sec":
                continue
            src = ARCHIVE/"eval"/r["file"]
            assert sha(src)==r["sha"]
            with np.load(src) as data:
                z = dict(data)
            assert np.array_equal(z["x"][1:],z["actual"][:-1])
            for i,key in enumerate(panel["keys"]):
                for t in range(15):
                    v = features(z,t,i)
                    if v is None:
                        continue
                    vectors.append(v)
                    entries.append((key,tag,r["task"],r["seed"],panel["head"],panel["i"],i,t+1))
                    # Labels and legacy alarm are not passed back into feature construction.
                    outcomes.append(tuple(int(z[k][t,i,z["target"][i]].min() < -TOL)
                                          for k in ("actual_room","base_room","pred_room")))
    assert Counter(tags.values())=={tag:80 for tag in TAGS}
    data = {k:np.asarray(v) for k,v in zip(("key","tag","task","seed","head","panel","offset","step"),
                                            zip(*entries),strict=True)}
    data["y"],data["raw"],data["alarm"] = np.asarray(outcomes,dtype=bool).T
    data["X"] = np.stack(vectors)
    assert np.isfinite(data["X"]).all() and np.array_equal(data["alarm"],data["X"][:,10]<-TOL)
    assert len(set(entries))==len(entries)
    counts = {}
    for task,n,pos in zip(TASKS,(9998,11098,12000),(117,14,0)):
        ids = data["task"]==task
        assert ids.sum()==n and data["y"][ids].sum()==pos
        counts[task] = [n,pos]
    wide = data["task"]=="wide"
    y,raw,alarm = [data[k]&wide for k in ("y","raw","alarm")]
    assert [alarm.sum(),(alarm&raw&~y).sum(),(alarm&raw&y).sum(),(y&~raw).sum(),(y&~alarm).sum()]==[303,202,97,18,20]
    for seed in (0,1):
        for tag in TAGS:
            target = y[wide & (data["tag"]==tag) & (data["seed"]==seed)]
            assert target.any() and not target.all()
    dest = DEST/"inputs.npz"
    with dest.open("xb") as fh:
        np.savez_compressed(fh,**data)
    dump(DEST/"ready.json",dict(**stamp,columns=COLS,data=sha(dest),counts=counts,
         fold_graphs=Counter(tags.values()),seconds=time.perf_counter()-start))
    print("READY",counts,len(COLS),flush=True)


if __name__=="__main__":
    extract()

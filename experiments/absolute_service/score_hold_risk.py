"""Out-of-fold scoring. Read sealed predictions only; do not load serialized estimators."""
from collections import defaultdict
from pathlib import Path
import csv
import time
import numpy as np

from risk_features import DEST, ARMS, TASKS, TAGS, sha, read, dump, panels, gate

MODES = ("sec",*ARMS)
SAMPLES = 5000


def table(name, rows):
    with (DEST/name).open("x",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def join():
    ready = read(DEST/"ready.json")
    entry = read(DEST/"fitted.json")
    assert all(ready[k]==v for k,v in gate().items())
    assert ready["data"]==entry["stamp"]["data"]==sha(DEST/"inputs.npz")
    assert len(entry["files"])==40
    with np.load(DEST/"inputs.npz") as packet:
        a = dict(packet)
    n = len(a["y"])
    score = {k:np.full(n,np.nan) for k in ARMS}
    fire = {k:np.zeros(n,bool) for k in ARMS}
    score["sec"] = -a["X"][:,10]
    fire["sec"] = a["alarm"]
    folds = []
    for name,h in entry["files"].items():
        loc = DEST/"probes"
        meta = loc/(name+".json")
        assert sha(meta)==h
        info = read(meta)
        assert info["stamp"]==entry["stamp"]
        assert all(sha(loc/f)==dig for f,dig in info["files"].items())
        arm,seed = info["arm"],info["seed"]
        i = TAGS.index(info["test"])
        ct = TAGS[(i+1)%5]
        assert info["calibration"]==ct and set(info["train_tags"])==set(TAGS)-{ct,info["test"]}
        with np.load(loc/(name+".npz")) as r:
            ca,pc,te,pt = (r[k] for k in ("cal","cal_scores","test","scores"))
        np.testing.assert_array_equal(ca,np.flatnonzero((a["task"]=="wide")&(a["seed"]==seed)&(a["tag"]==ct)))
        np.testing.assert_array_equal(te,np.flatnonzero((a["seed"]==seed)&(a["tag"]==TAGS[i])))
        # Independent check by walking ascending unique scores until feasible.
        neg = pc[~a["y"][ca]]
        limit = next((v for v in np.unique(pc) if np.count_nonzero(neg>=v)*100<=len(neg)),2.)
        assert info["threshold"]==limit and np.isnan(score[arm][te]).all()
        score[arm][te] = pt
        fire[arm][te] = pt>=limit
        focus = te[a["task"][te]=="wide"]
        cross = a["y"][focus]
        stats = basic(cross,score[arm][focus],fire[arm][focus])
        assert stats["tp"]==info["tp"] and stats["fp"]==info["fp"]
        assert abs(stats["ap"]-info["ap"])<1.e-12
        folds.append(dict(arm=arm,seed=seed,test=TAGS[i],calibration=ct,train="|".join(info["train_tags"]),
            train_n=info["train"][0], train_pos=info["train"][1],cal_n=len(ca), cal_pos=int(a["y"][ca].sum()),
            threshold=limit,cal_fp=info["cal_fp"],fit_seconds=info["fit_seconds"],
            predict_seconds=info["predict_seconds"],**stats))
    assert all(np.isfinite(x).all() for x in score.values())
    table("folds.csv",folds)
    return a,score,fire,dict(fit_seconds=sum(k["fit_seconds"] for k in folds),
          predict_seconds=sum(k["predict_seconds"] for k in folds),wall_fit=entry["wall_seconds"],
          extract=ready["seconds"])


def ap(y,p):
    if not y.any() or y.all():
        return None
    order = np.argsort(-p,kind="stable")
    ends = np.r_[np.diff(p[order])!=0,True]
    tp = np.cumsum(y[order])[ends]
    return float(np.dot(np.diff(tp,prepend=0),tp/(np.flatnonzero(ends)+1))/tp[-1])


def basic(y,p,fire):
    n = len(y)
    hits,errors,total = map(int,((fire&y).sum(),(fire&~y).sum(),y.sum()))
    return dict(n=n,pos=total,tp=hits,fp=errors,fn=total-hits,tn=n-total-errors,
        recall=hits/total if total else None, fpr=errors/(n-total) if total<n else None,
        precision=hits/(hits+errors) if hits+errors else None,ap=ap(y,p))


def bootstrap(y,p,ids,weights):
    # A topology's count applies to every row in the cluster, including ties.
    order = np.argsort(-p,kind="stable")
    s,ix,target = p[order],ids[order],y[order]
    ends = np.r_[np.diff(s)!=0, True]
    values = []
    for start in range(0,len(weights),100):
        w = weights[start:start+100,ix]
        den = np.cumsum(w,axis=1)[:,ends]
        pos = np.cumsum(w*target,axis=1)[:,ends]
        precision = pos/np.maximum(1,den)
        nums = (np.diff(pos,prepend=0,axis=1)*precision).sum(axis=1)
        assert (pos[:,-1]>0).all()
        values.extend(nums/pos[:,-1])
    return np.asarray(values)


def paired(a,score):
    which = a["task"]=="wide"
    keys,ids = np.unique(a["key"][which],return_inverse=True)
    n = len(keys)
    assert n==200
    w = np.random.default_rng(1214).multinomial(n,np.full(n,1/n),size=SAMPLES)
    weights = np.vstack([np.ones(n,dtype=int),w])
    curves = {}
    for mode in MODES:
        draws = []
        for sd in (0,1):
            mask = a["seed"][which]==sd
            y,p = a["y"][which][mask],score[mode][which][mask]
            assert len(set(ids[mask]))==n
            values = bootstrap(y,p,ids[mask],weights)
            assert abs(values[0]-ap(y,p))<1.e-12
            draws.append(values)
        curves[mode] = np.stack([*draws,np.mean(draws,axis=0)])
    def summarize(v):
        return {k:dict(value=float(row[0]),ci=np.quantile(row[1:],[.025,.975]).tolist())
                for k,row in zip(("seed0","seed1","mean"),v)}
    results = {m:summarize(curves[m]) for m in MODES}
    for x,y in (("11","01"),("11","10"),("10","00"),("01","00")):
        results[x+"-"+y] = summarize(curves[x]-curves[y])
    return results

def episode_masks(a,fire):
    idx = defaultdict(list)
    episode = ("task","key","seed","head")
    for j,v in enumerate(zip(*(a[k] for k in episode))):
        idx[v].append(j)
    prefix = np.zeros(len(a["y"]),bool)
    first = np.zeros_like(prefix)
    logs = []
    for panel in panels():
        for r in panel["rows"]:
            if r["arm"]!="sec":
                continue
            for key in panel["keys"]:
                ident = (r["task"],key,r["seed"],panel["head"])
                rows = np.asarray(idx.pop(ident,[]),int)
                steps = a["step"][rows]
                assert (np.diff(steps)>0).all()
                events = steps[a["y"][rows]]
                initial = int(events[0]) if len(events) else 0
                prefix[rows] = steps<=initial if initial else True
                first[rows] = steps==initial
                rec = dict(zip(episode,ident),tag=panel["tag"],eligible=len(rows),first_cross=initial)
                for arm in MODES:
                    alerts = steps[fire[arm][rows]]
                    rec["first_"+arm] = int(alerts[0]) if len(alerts) else 0
                logs.append(rec)
    assert not idx and len(logs)==2400 and np.array_equal(prefix&a["y"],first)
    table("episodes.csv",logs)
    return prefix, first,logs


def run():
    start = time.perf_counter()
    a,score,fire,timing = join()
    y,alarm,raw = a["y"], a["alarm"], a["raw"]
    prefix,first,logs = episode_masks(a,fire)
    subgroups = dict(rescued=alarm&raw&~y, residual=alarm&raw&y, introduced=~raw&y,
                     unflagged=~alarm&y, missed_raw=~alarm&raw&y, safe_new_alert=~alarm&~y)
    wide = a["task"]=="wide"
    assert int((first&wide).sum())==103
    assert [int((wide&g).sum()) for g in list(subgroups.values())[:5]]==[202,97,18,20,2]
    fields = ["task","tag","key","seed","head","panel","offset","step","y","raw","alarm"]
    rows = []
    for j in range(len(y)):
        row = {k:(int(a[k][j]) if a[k].dtype.kind=="b" else a[k][j]) for k in fields}
        row.update(prefix=int(prefix[j]),first_cross=int(first[j]))
        for mode in MODES:
            row["p_"+mode] = score[mode][j]
            row["fire_"+mode] = int(fire[mode][j])
        rows.append(row)
    table("oof.csv",rows)
    result = {}
    for task in TASKS:
        metrics = {}
        for tag in ("all","seed0","seed1"):
            take = a["task"]==task
            if tag!="all":
                take &= a["seed"]==int(tag[-1])
            samples = [v for v in logs if v["task"]==task and
                       (tag=="all" or v["seed"]==int(tag[-1])) and v["eligible"]]
            danger = [v for v in samples if v["first_cross"]]
            record = {}
            for arm in MODES:
                def describe(ids):
                    return basic(y[ids],score[arm][ids],fire[arm][ids])
                column = "first_"+arm
                cases = {k:dict(n=int((take&g).sum()),flagged=int((take&g&fire[arm]).sum()))
                         for k,g in subgroups.items()}
                record[arm] = dict(full=describe(take),prefix=describe(take&prefix),
                    strata=cases,eligible_episodes=len(samples),unsafe_episodes=len(danger),
                    no_loss_but_warned=sum(bool(v[column] and not v["first_cross"]) for v in samples),
                    first_alarm_exact=sum(v[column]==v["first_cross"] for v in danger),
                    earlier_false_alarm=sum(0<v[column]<v["first_cross"] for v in danger))
            metrics[tag] = record
        result[task] = metrics
    intervals = paired(a,score)
    delta = intervals["11-01"]
    main = result["wide"]["all"]["11"]["full"]
    checks = dict(both_seeds=all(delta[k]["value"]>0 for k in ("seed0","seed1")),
                  interval=delta["mean"]["ci"][0]>0, hit=main["tp"]>=97,fp=main["fp"]<=103)
    timing["reduce_seconds"] = time.perf_counter()-start
    files = {k:sha(DEST/k) for k in ("ready.json","fitted.json","oof.csv","episodes.csv","folds.csv")}
    dump(DEST/"results.json",dict(metrics=result,paired_ap=intervals,clusters=200,draws=SAMPLES,
        checks=checks,passed=all(checks.values()),timing=timing,files=files,script=sha(Path(__file__))))
    print("SCORED",checks,delta["mean"],timing)


if __name__=="__main__":
    run()

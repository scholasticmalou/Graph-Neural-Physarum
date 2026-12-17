"""Check P1b from archived labels and out-of-fold arrays, without loading any estimators."""
from pathlib import Path
import numpy as np

from verify import read, sha, TOL, read_csv
from risk_features import ARMS, TAGS, DEST, gate, test, ARCHIVE, panels


def ranking(labels, probs):
    # Collapse ties before computing precision at positive ranks.
    levels,rank = np.unique(probs,return_inverse=True)
    tp = np.bincount(rank[labels],minlength=len(levels))[::-1]
    total = np.bincount(rank)[::-1]
    return (tp*np.cumsum(tp)/np.cumsum(total)).sum()/tp.sum()


def verify():
    test()
    locked = read(DEST/"ready.json")
    assert all(locked[k]==v for k,v in gate().items())
    assert locked["data"]==sha(DEST/"inputs.npz")
    fit = read(DEST/"fitted.json")
    summary = read(DEST/"results.json")
    assert sha(Path(__file__).with_name("fit_hold_risk.py"))==fit["stamp"]["driver"]
    assert sha(Path(__file__).with_name("score_hold_risk.py"))==summary["script"]
    for name,h in summary["files"].items():
        assert sha(DEST/name)==h
    with np.load(DEST/"inputs.npz") as packet:
        a = dict(packet)
    rows = read_csv(DEST/"oof.csv")
    assert len(rows)==len(a["y"])==33096
    entries = {(int(r["panel"]),int(r["seed"]),r["task"],int(r["offset"]),int(r["step"])):i
               for i,r in enumerate(rows)}
    assert len(entries)==len(rows)
    for panel in panels():
        for m in panel["rows"]:
            if m["arm"]!="sec":
                continue
            with np.load(ARCHIVE/"eval"/m["file"]) as z:
                users = z["target"]
                room = np.concatenate((z["start_room"][None],z["actual_room"]))
                cur = np.where(users,room,np.inf).min(-1)
                pred = np.where(users,z["pred_room"],np.inf).min(-1)
                raw = np.where(users,z["base_room"],np.inf).min(-1)
            for t,j in zip(*np.where(cur[:-1]>=-TOL)):
                i = entries.pop((panel["i"],m["seed"],m["task"],j,t+1))
                r = rows[i]
                assert panel["keys"][j]==r["key"]==a["key"][i] and panel["tag"]==r["tag"]==a["tag"][i]
                assert a["X"][i,0]==cur[t,j] and a["X"][i,10]==pred[t,j]
                for label,value in (("y",cur[t+1,j]),("raw",raw[t,j]),("alarm",pred[t,j])):
                    assert int(r[label])==a[label][i]==(value < -TOL)
    assert not entries
    wide = a["task"]=="wide"
    scores = {m:np.array([float(r["p_"+m]) for r in rows]) for m in ARMS}
    alarms = {m:np.array([r["fire_"+m]=="1" for r in rows]) for m in ARMS}
    counted = {m:np.zeros(len(rows),dtype=int) for m in ARMS}
    loc = DEST/"probes"
    for name,signature in fit["files"].items():
        f = loc/(name+".json")
        assert sha(f)==signature
        desc = read(f)
        arm = desc["arm"]
        for member,d in desc["files"].items():
            assert sha(loc/member)==d
        with np.load(loc/(name+".npz")) as z:
            ca,pc,te,pt = [z[k] for k in ("cal","cal_scores","test","scores")]
        assert np.array_equal(scores[arm][te],pt)
        seed = a["seed"]==desc["seed"]
        ti = TAGS.index(desc["test"])
        valid = a["tag"]==TAGS[(ti+1)%5]
        target = a["tag"]==desc["test"]
        assert np.array_equal(np.flatnonzero(seed & target),te)
        assert np.array_equal(np.flatnonzero(seed & valid & wide),ca)
        train = set(a["key"][seed & wide & ~target & ~valid])
        assert not train.intersection(a["key"][ca]) and not train.intersection(a["key"][te])
        assert not set(a["key"][ca]).intersection(a["key"][te])
        neg = pc[~a["y"][ca]]
        # The first disallowed negative sets a strict floor for any passing threshold.
        floor = sorted(neg, reverse=True)[len(neg)//100]
        cutoff = min((v for v in pc if v>floor),default=2.)
        assert desc["threshold"]==cutoff and np.array_equal(alarms[arm][te],pt>=cutoff)
        counted[arm][te] += 1
    for arm in ARMS:
        assert (counted[arm]==1).all()
        for seed in (0,1):
            take = wide & (a["seed"]==seed)
            value = ranking(a["y"][take],scores[arm][take])
            assert abs(value-summary["paired_ap"][arm][f"seed{seed}"]["value"])<1.e-12
        for task in ("wide","tight","nominal"):
            mask = a["task"]==task
            r = summary["metrics"][task]["all"][arm]
            for name,region in (("full",mask),("prefix",mask & np.array([v["prefix"]=="1" for v in rows]))):
                assert r[name]["tp"]==(region & a["y"] & alarms[arm]).sum()
                assert r[name]["fp"]==(region & ~a["y"] & alarms[arm]).sum()
    print("PASS: sealed inputs, 40 models, 33096 rows, held-out folds, thresholds, AP, TP and FP.")


if __name__=="__main__":
    verify()

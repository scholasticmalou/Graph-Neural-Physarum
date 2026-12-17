"""Score the two layout arms and independent corrected-move physics reference."""
from pathlib import Path
import csv
import numpy as np
import time

from fit_binding import B, OUT, PLAN, MODES, TAGS, load, read, sha, dump
import score_hold_risk as reduce

ARMS = ("sec","11","bag","bind","post")


def compare(a,post):
    fit = read(OUT/"fitted.json")
    assert fit["stamp"]["input"]==sha(OUT/"replayed.json")
    assert fit["stamp"]["driver"]==sha(Path(__file__).with_name("fit_binding.py"))
    n = len(post)
    scores = dict(sec=-a["X"][:,10],post=-post)
    fire = dict(sec=a["alarm"],post=post<-1.e-4)
    assert sha(B/"oof.csv")==read(B/"results.json")["files"]["oof.csv"]
    with (B/"oof.csv").open(encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    for j,r in enumerate(rows):
        assert all(str(a[k][j])==r[k] for k in ("key","step","seed","head","task"))
        assert int(r["y"])==a["y"][j]
    scores["11"] = np.array([float(r["p_11"]) for r in rows])
    fire["11"] = np.array([int(r["fire_11"]) for r in rows],bool)
    assert len(fit["files"])==20
    for arm in MODES:
        scores[arm] = np.full(n,np.nan)
        fire[arm] = np.zeros(n,bool)
    folds = []
    for name,digest in fit["files"].items():
        folder = OUT/"probes"
        record = folder/(name+".json")
        assert sha(record)==digest
        row = read(record)
        assert row["stamp"]==fit["stamp"] and all(sha(folder/f)==h for f,h in row["files"].items())
        arm,k = row["arm"],row["seed"]
        with np.load(folder/(name+".npz")) as r:
            ca,pc,te,p = (r[key] for key in ("cal","cal_scores","test","scores"))
        fold = TAGS.index(row["test"])
        cal = TAGS[(fold+1)%5]
        assert cal==row["calibration"]
        sd = a["seed"]==k
        wide = a["task"]=="wide"
        assert np.array_equal(te,np.flatnonzero(sd & (a["tag"]==row["test"])))
        assert np.array_equal(ca,np.flatnonzero(sd & (a["tag"]==cal) & wide))
        old = B/"probes"/f"11_{k}_{fold}.npz"
        with np.load(old) as r:
            assert np.array_equal(r["test"],te) and np.array_equal(r["cal"],ca)
        assert not set(a["key"][ca])&set(a["key"][te])
        assert set(row["train_tags"])==set(TAGS)-{cal,row["test"]}
        neg = pc[~a["y"][ca]]
        floor = sorted(neg,reverse=True)[len(neg)//100]
        cutoff = min((v for v in pc if v>floor),default=2.)
        assert row["threshold"]==cutoff and np.isnan(scores[arm][te]).all()
        scores[arm][te] = p
        fire[arm][te] = p>=cutoff
        part = te[wide[te]]
        stats = reduce.basic(a["y"][part],scores[arm][part],fire[arm][part])
        assert abs(stats["ap"]-row["ap"])<1.e-12 and (stats["tp"],stats["fp"])==(row["tp"],row["fp"])
        fields = ("arm","seed","test","calibration","threshold","cal_fp","fit_seconds","predict_seconds")
        folds.append({**{k:row[k] for k in fields},**stats})
    assert all(np.isfinite(v).all() for v in scores.values())
    return scores,fire,folds


def intervals(a,scores):
    take = a["task"]=="wide"
    topo,ids = np.unique(a["key"][take],return_inverse=True)
    assert len(topo)==200
    w = np.random.default_rng(1214).multinomial(200,np.full(200,1/200),5000)
    weights = np.vstack([np.ones(200,int),w])
    by_arm = {}
    for arm in ARMS:
        x=[]
        for sd in (0,1):
            use = a["seed"][take]==sd
            y,p = a["y"][take][use],scores[arm][take][use]
            v = reduce.bootstrap(y,p,ids[use],weights)
            assert abs(v[0]-reduce.ap(y,p))<1.e-12
            x.append(v)
        by_arm[arm]=np.stack([*x,np.mean(x,axis=0)])
    def ci(M):
        return {name:dict(value=float(x[0]),ci=np.quantile(x[1:],[.025,.975]).tolist())
                for name,x in zip(("seed0","seed1","mean"),M)}
    stats = {k:ci(z) for k,z in by_arm.items()}
    for x,y in (("bind","bag"),("bind","11"),("bag","11"),("post","bind")):
        stats[x+"-"+y] = ci(by_arm[x]-by_arm[y])
    for arm in ("sec","11"):
        for k in ("seed0","seed1","mean"):
            assert abs(stats[arm][k]["value"]-read(B/"results.json")["paired_ap"][arm][k]["value"])<1.e-12
    return stats

def summarize(a,score,alarm):
    prefix,first,episodes = reduce.episode_masks(a,alarm)
    y,risk,legacy = (a[k] for k in ("y","raw","alarm"))
    strata = dict(saved=legacy&risk&~y,residual=legacy&risk&y,missed=y&~legacy,
                  new=y&~risk,old_blind=y&risk&~legacy)
    w = a["task"]=="wide"
    assert int((first&w).sum())==103
    assert [int((w&v).sum()) for v in strata.values()]==[202,97,20,18,2]
    fields = ("task","tag","key","head","seed","panel","offset","step")
    rows=[]
    for j in range(len(y)):
        row = {k:a[k][j] for k in fields}
        row.update(y=int(y[j]),raw=int(risk[j]),first=int(first[j]),prefix=int(prefix[j]))
        for name in ARMS:
            row["p_"+name]=score[name][j]
            row["fire_"+name]=int(alarm[name][j])
        rows.append(row)
    reduce.table("oof.csv",rows)
    results={}
    for task in ("wide","tight","nominal"):
        bins = {}
        for sd in ("all","seed0","seed1"):
            take = a["task"]==task
            if sd!="all":
                take &= a["seed"]==int(sd[-1])
            seen = [e for e in episodes if e["task"]==task and e["eligible"] and
                    (sd=="all" or e["seed"]==int(sd[-1]))]
            records={}
            for name in ARMS:
                f = alarm[name]
                def describe(idx):
                    return reduce.basic(y[idx],score[name][idx],f[idx])
                col = "first_"+name
                records[name]=dict(full=describe(take),prefix=describe(take&prefix),
                    first_exact=sum(e["first_cross"]>0 and e["first_cross"]==e[col] for e in seen),
                    safe_episodes_warned=sum(bool(not e["first_cross"] and e[col]) for e in seen),
                    strata={k:[int((mask&take&f).sum()),int((mask&take).sum())] for k,mask in strata.items()})
            bins[sd]=records
        results[task]=bins
    return results


def main():
    start = time.perf_counter()
    reduce.DEST,reduce.MODES = OUT,ARMS
    a,post = load()
    scores,alarm,folds = compare(a,post)
    reduce.table("folds.csv",folds)
    stats = summarize(a,scores,alarm)
    ci = intervals(a,scores)
    def passes(tag):
        return bool(ci[tag]["mean"]["ci"][0]>0 and
                    all(ci[tag][k]["value"]>0 for k in ("seed0","seed1")))
    main = stats["wide"]["all"]["bind"]["full"]
    checks = dict(over_bag=passes("bind-bag"),over_previous=passes("bind-11"),
                  tp=main["tp"]>=97,fp=main["fp"]<=103)
    causal = read(OUT/"causal.json")
    assert causal["files"]==read(OUT/"replayed.json")["hashes"]
    assert causal["eligible"]==len(a["y"])
    assert causal["code"]==sha(Path(__file__).with_name("verify_online.py"))
    for task,data in stats.items():
        m = data["all"]["post"]["full"]
        assert sum(r["task"]==task for r in causal["errors"])==m["fp"]+m["fn"]
    files = {f:sha(OUT/f) for f in ("replayed.json","causal.json","paths.npz","fitted.json",
                                    "folds.csv","oof.csv","episodes.csv")}
    data = dict(metrics=stats,checks=checks,passed=all(checks.values()),paired=ci,files=files,
         seconds=dict(total=time.perf_counter()-start,fit=sum(r["fit_seconds"] for r in folds),
                      predict=sum(r["predict_seconds"] for r in folds)),
         script=sha(Path(__file__)),plan=sha(PLAN))
    dump(OUT/"summary.json",data)
    print("SCORED",checks,ci["bind-bag"]["mean"],ci["bind-11"]["mean"])


if __name__=="__main__":
    main()

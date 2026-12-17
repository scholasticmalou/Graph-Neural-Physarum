"""Independent P1c verification without PyTorch, sklearn, or estimator deserialization."""
from pathlib import Path
import csv
import numpy as np

from fit_binding import OUT, PLAN, ROOT, MODES, TAGS, load, bag, sha, read


def ap_by_event(y,p,ids,weights):
    # At each positive score, include every topology with multiplicity, including ties.
    def counts(take):
        return np.bincount(ids[take],minlength=weights.shape[1])
    total = np.stack([counts(p>=v) for v in p[y]])
    hits = np.stack([counts((p>=v)&y) for v in p[y]])
    precision = (weights@hits.T)/np.maximum(weights@total.T,1)
    mass = weights[:,ids[y]]
    return (mass*precision).sum(axis=1)/mass.sum(axis=1)


def verify():
    p0 = ROOT/"archive/absolute_service_20261214"
    summary = read(OUT/"summary.json")
    assert summary["plan"]==sha(PLAN)
    assert summary["script"]==sha(Path(__file__).with_name("report_binding.py"))
    assert all(sha(OUT/n)==sig for n,sig in summary["files"].items())
    replay = read(OUT/"replayed.json")
    assert replay["hashes"]["extract_binding.py"]==sha(Path(__file__).with_name("extract_binding.py"))
    assert all(sha(OUT/"replay"/n)==h for n,h in replay["replay"].items())
    causal = read(OUT/"causal.json")
    assert causal["code"]==sha(Path(__file__).with_name("verify_online.py"))
    assert causal["max_difference"]<1.e-8 and causal["moves"]==36000
    a,post = load()
    with (OUT/"oof.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows)==33096
    original = read(p0/"evaluated.json")
    lookup = {}
    for j,r in enumerate(rows):
        assert all(r[k]==str(a[k][j]) for k in ("seed","task","head","step","tag","key","panel","offset"))
        lookup[int(r["panel"]),r["task"],int(r["seed"]),int(r["step"]),int(r["offset"])] = j
    assert len(lookup)==len(rows)
    for i,h in original["files"].items():
        hdr = p0/"eval"/(i+".json")
        assert sha(hdr)==h
        for m in read(hdr)["rows"]:
            if m["arm"]!="sec":
                continue
            f = hdr.parent/m["file"]
            assert sha(f)==m["sha"]
            with np.load(f) as z:
                room = np.concatenate([z["start_room"][None],z["actual_room"]])
                bad = ((room<-1.e-4)&z["target"]).any(-1)
                raw = ((z["base_room"]<-1.e-4)&z["target"]).any(-1)
            with np.load(OUT/"replay"/f'{i}_{m["task"]}_{m["seed"]}.npz') as v:
                forecast,paths = v["post"],v["features"]
            for t,j in zip(*np.where(~bad[:-1])):
                n = lookup.pop((int(i),m["task"],m["seed"],t+1,j))
                assert bad[t+1,j]==a["y"][n]==int(rows[n]["y"])
                assert raw[t,j]==a["raw"][n]==int(rows[n]["raw"])
                assert -float(rows[n]["p_post"])==forecast[t,j]==post[n]
                assert np.array_equal(paths[t,j].ravel(),a["X"][n,34:])
    assert not lookup
    v = a["X"][:,34:].reshape(len(rows),4,9)
    assert np.array_equal(bag(v),np.array([sorted(map(tuple,r)) for r in v]))
    counted={m:np.zeros(len(rows),int) for m in MODES}
    fit = read(OUT/"fitted.json")
    assert fit["stamp"]["driver"]==sha(Path(__file__).with_name("fit_binding.py"))
    for name,sig in fit["files"].items():
        f = OUT/"probes"/(name+".json")
        r = read(f)
        assert sha(f)==sig and all(sha(f.parent/k)==v for k,v in r["files"].items())
        with np.load(f.with_suffix(".npz")) as d:
            te,pt,ca,pc = [d[k] for k in ("test","scores","cal","cal_scores")]
        arm,sd = r["arm"],a["seed"]==r["seed"]
        test = a["tag"]==r["test"]
        cal = a["tag"]==TAGS[(TAGS.index(r["test"])+1)%5]
        assert np.array_equal(te,np.flatnonzero(sd&test))
        assert np.array_equal(ca,np.flatnonzero(sd&cal&(a["task"]=="wide")))
        train = set(a["key"][sd&~test&~cal&(a["task"]=="wide")])
        assert not (train & set(a["key"][ca]) or train & set(a["key"][te]))
        assert not set(a["key"][ca])&set(a["key"][te])
        neg = pc[~a["y"][ca]]
        cutoff = next((x for x in sorted(set(pc)) if (neg>=x).sum()*100<=len(neg)),2.)
        assert r["threshold"]==cutoff
        assert all(float(rows[j]["p_"+arm])==x and int(rows[j]["fire_"+arm])==(x>=cutoff)
                   for j,x in zip(te,pt,strict=True))
        counted[arm][te]+=1
    assert all((v==1).all() for v in counted.values())
    wide = a["task"]=="wide"
    keys,ids = np.unique(a["key"][wide],return_inverse=True)
    assert len(keys)==200
    w = np.random.default_rng(1214).multinomial(200,np.full(200,.005),5000)
    weights = np.vstack((np.ones(200),w))
    stats={}
    for arm in ("sec","11","bag","bind","post"):
        scores=np.asarray([float(r["p_"+arm]) for r in rows])
        fire=np.asarray([int(r["fire_"+arm]) for r in rows],bool)
        if arm=="post":
            assert np.array_equal(fire,post<-1.e-4)
        for task in ("wide","tight","nominal"):
            cohort = a["task"]==task
            metric = summary["metrics"][task]["all"][arm]["full"]
            assert metric["tp"]==(cohort&fire&a["y"]).sum()
            assert metric["fp"]==(cohort&fire&~a["y"]).sum()
        sd = a["seed"][wide]
        stats[arm] = np.mean([ap_by_event(a["y"][wide][sd==k],scores[wide][sd==k],ids[sd==k],weights)
                              for k in (0,1)],axis=0)
    for tag,ref in summary["paired"].items():
        col = tag.split("-")
        arr = stats[col[0]] if len(col)==1 else stats[col[0]]-stats[col[1]]
        np.testing.assert_allclose([arr[0],*np.quantile(arr[1:],[.025,.975])],
                                   [ref["mean"]["value"],*ref["mean"]["ci"]],rtol=0,atol=1.e-12)
    print("PASS: 300 jobs, 33096 aligned rows, 20 fits, thresholds and 5000 clustered AP draws.")


if __name__=="__main__":
    verify()

"""Fixed P1b histogram probes. One fit per arm/seed/fold; no policy learning."""
from multiprocessing import get_context
import pickle
import sys
import time
import numpy as np

# Skip optional pandas extensions during sklearn import, not during type checks.
arrays_only = __name__=="__main__" and "pandas" not in sys.modules
if arrays_only:
    sys.modules["pandas"] = None
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
if arrays_only:
    del sys.modules["pandas"]

from risk_features import DEST, ARMS, TAGS, dump, gate, select, sha, read, Path

CFG = dict(max_iter=100,learning_rate=.08,max_leaf_nodes=15,min_samples_leaf=20,
           l2_regularization=1.,early_stopping=False,random_state=1214)
RUNS = DEST/"probes"


def threshold(y,p):
    # Predict >= threshold. A tied block may not be split to use the remaining allowance.
    levels, inverse = np.unique(p,return_inverse=True)
    fp = np.bincount(inverse[~y],minlength=len(levels))[::-1].cumsum()[::-1]
    valid = np.flatnonzero(100*fp <= (~y).sum())
    return float(levels[valid[0]]) if len(valid) else 2.


def fit(job):
    arm, seed, i = job
    name = f"{arm}_{seed}_{i}"
    test, cal = TAGS[i], TAGS[(i+1)%5]
    basis = dict(test=test,calibration=cal,arm=arm,seed=seed,stamp=STAMP)
    record = RUNS/(name+".json")
    if record.exists():
        state = read(record)
        assert all(state[k]==v for k,v in basis.items())
        assert all(sha(RUNS/f)==h for f,h in state["files"].items())
        return name
    train_tags = [k for k in TAGS if k not in (test,cal)]
    wide = (A["task"]=="wide") & (A["seed"]==seed)
    tr = wide & np.isin(A["tag"],train_tags)
    ca = wide & (A["tag"]==cal)
    te = (A["seed"]==seed) & (A["tag"]==test)
    keys = [set(A["key"][idx]) for idx in (tr,ca,te)]
    assert not (keys[0]&keys[1] or keys[0]&keys[2] or keys[1]&keys[2])
    assert list(map(len,keys))==[120,40,80]
    y = A["y"]
    assert all(0<y[idx].sum()<idx.sum() for idx in (tr,ca,te & wide))
    X = select(A["X"], arm)
    start = time.perf_counter()
    m = HistGradientBoostingClassifier(**CFG).fit(X[tr],y[tr])
    fitted = time.perf_counter()
    assert m.n_iter_==100
    pc = m.predict_proba(X[ca])[:,1]
    limit = threshold(y[ca],pc)
    assert 100*((pc>=limit) & ~y[ca]).sum() <= (~y[ca]).sum()
    pt = m.predict_proba(X[te])[:,1]
    assert np.isfinite(pt).all()
    elapsed = time.perf_counter()-fitted
    pred = RUNS/(name+".npz")
    model = RUNS/(name+".pkl")
    np.savez_compressed(pred,cal=np.flatnonzero(ca),cal_scores=pc,
                        test=np.flatnonzero(te),scores=pt)
    model.write_bytes(pickle.dumps(m,protocol=5))
    take = wide[te]
    wt, ws = y[te][take],pt[take]
    def counts(idx):
        return [int(idx.sum()),int(y[idx].sum())]
    dump(record,dict(**basis,train_tags=train_tags,train=counts(tr),cal=counts(ca),
        wide=counts(te&wide),threshold=limit,cal_fp=int(((pc>=limit)&~y[ca]).sum()),
        tp=int((wt & (ws>=limit)).sum()),fp=int((~wt & (ws>=limit)).sum()),
        ap=float(average_precision_score(wt,ws)),fit_seconds=fitted-start,
        predict_seconds=elapsed,files={f.name:sha(f) for f in [model,pred]}))
    return name


def main():
    global STAMP,A
    test_y = np.r_[np.ones(1,bool),np.zeros(100,bool)]
    assert threshold(test_y,np.r_[1.,.8,.8,np.zeros(98)])==1.
    assert threshold(test_y,np.r_[1.,.8,.7,np.zeros(98)])==.8
    assert threshold(test_y,np.ones(101))==2.
    ready = read(DEST/"ready.json")
    assert all(ready[k]==v for k,v in gate().items())
    assert ready["data"]==sha(DEST/"inputs.npz")
    STAMP = dict(data=ready["data"],driver=sha(Path(__file__)),params=CFG,
                 numpy=np.__version__,sklearn=sklearn.__version__,python=sys.version)
    with np.load(DEST/"inputs.npz") as packet:
        A=dict(packet)
    RUNS.mkdir(exist_ok=True)
    jobs = [(arm,seed,i) for seed in (0,1) for i in range(5) for arm in ARMS]
    start = time.perf_counter()
    with get_context("fork").Pool(4) as pool:
        ids = []
        for name in pool.imap_unordered(fit,jobs):
            ids.append(name)
            print(len(ids),name,flush=True)
    assert len(set(ids))==40
    dump(DEST/"fitted.json",dict(stamp=STAMP,wall_seconds=time.perf_counter()-start,
         files={name:sha(RUNS/(name+".json")) for name in sorted(ids)}))
    print("FITTED",len(ids))


if __name__=="__main__":
    main()

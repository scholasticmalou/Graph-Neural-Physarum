"""X4a. Synthetic archive and offline losses only; no policy or solver imports."""
import csv
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
AR = ROOT / "archive"
X1 = AR/"micro_exchange_20261215"
X2 = AR/"micro_x2_20261215"
X3 = AR/"micro_learn_20261215"
GATE = AR/"micro_gate_20261215"
GEOM = AR/"micro_p2_train_20261214"/"geometry.npz"
PROTOCOL = ROOT/"experiments/protocols/GENFP_MICRO_SUFFIX_2026-12-15.md"
FILES = {PROTOCOL:"a7c3c8834635753796fec1c5f8d47016cff587bd7891ac6bc37540b9a290fddf",
         X1/"finished.json":"fde3eda76010330b560bc95cacd432a03eb868c96cce8fb8c0daf2ad3b80bb14",
         X2/"finished.json":"54db40594bccff012dc0b4426cf52aec1da448ab8cc12530cf387ab46e8a4e2e",
         X3/"finished.json":"32d05957a55d65ef6afdec3ecdc13cb4a459730ed75fe47b0994653dfe7adb3f",
         X3/"sealed.json":"c6a97a16eb7087c9206b424f7b4b3c750d5fcecec89e383bc0a12e3681bae591",
         GATE/"synthetic.json":"9948dd2806645789f1a0f74dab2309aba4f8e45100b7ca054c23afdf46f7f807",
         X3/"analysis/paths.csv":"84934712dfffaa2f64815c3fc6eb9a222214f5bae5673afd8145f6fe76ee08f1",
         X3/"mechanism/objective.csv":"71d5a0bbc07aea84b05572966b6df4112ee10e3150ab6f2e987d5ee85ea1015b",
         X3/"forecast.csv":"2f24e9d42833de109fb3f2b45320fdd65311566e4faebedb9f69504f8f41a304",
         X3/"work.csv":"1a6327f401035c87e23e776ed3173440db69d621d6086c2fb240fe7351c464de",
         GEOM:"f2b2b86d6c265e10b438f7cd2ea3084bf90277cf320de0c32c5a8a01fd2f3a6f"}

INTACT = ("id_24","ood_42","equal_pressure_24")
EVENTS = ("event_id_24","event_ood_42")
TEST = INTACT[:2]
T = 15
TOL = 1.e-6
SCALE = 8.534755102590253
DELTA = np.log1p(.02)
EPS = DELTA/T
SIGN = 1.e-12
SCHEMES = ("old","max","smooth","gate_only","max_gate","smooth_gate",
           "limit","smooth_limit","bad_suffix_count","soft_count")
LEARN = {"hl":"h", "sql":"sq", "sq0":"halfsoft"}
PAIRS = (("h","hl"),("sq0","sql"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x",encoding="utf8") as fp:
        json.dump(value,fp,ensure_ascii=False,allow_nan=False,indent=1)


def rows(path):
    with path.open(encoding="utf8") as fp:
        yield from csv.DictReader(fp)


def table(path, data):
    with path.open("x",encoding="utf8",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def lock():
    for path, digest in FILES.items():
        if sha(path)!=digest:
            raise ValueError(path)
    assert all(r["scale"]==SCALE for r in read(X3/"sealed.json")["entries"].values())
    setup = read(X3/"finished.json")["setup"]
    grouped = [set(setup[p]["keys"]) for p in ("train_64","val_20",*INTACT)]
    assert [len(v) for v in grouped]==[64,20,24,16,24] and len(set.union(*grouped))==148
    return {k.relative_to(ROOT).as_posix():v for k,v in FILES.items()}


@contextmanager
def packet(part,seed,parent,arm=""):
    if part not in INTACT+EVENTS or seed not in (0,1):
        raise ValueError("outside frozen synthetic panel")
    name = (LEARN[arm] if parent==X3 else "damage_gated")+str(seed)+".npz"
    path = parent/("scores" if parent==GATE else "runs")/(part+"_"+name)
    info = read(parent/("synthetic.json" if parent==GATE else "finished.json"))
    x3 = read(X3/"finished.json")["setup"][part]
    if sha(path)!=info["files"][path.name]:
        raise ValueError(path)
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(str(z["meta"]))
        prior = read(X3/"sealed.json")["entries"]["h"+str(seed)]["backbone"]
        assert meta["split"]==part and meta["seed"]==seed
        assert meta["keys"]==x3["keys"]==info["setup"][part]["keys"]
        assert meta.get("backbone",meta.get("state"))==prior
        if part in EVENTS:
            assert info["setup"][part]["events"]==x3["events"]
        yield z,meta


def validate(r,e):
    if r.shape!=e.shape or r.ndim<1 or r.shape[-1]==0:
        raise ValueError("unaligned frames")
    if not (np.isfinite(r).all() and np.isfinite(e).all() and
            (r>=0).all() and (r<=np.log(2)+SIGN).all()):
        raise ValueError("invalid deficit or power")


def suffix(r):
    # rho <= log(2) and fixed epsilon keep FP64 expm1 finite.
    rev=r[...,::-1]
    mx=np.maximum.accumulate(rev,axis=-1)[...,::-1]
    sm=EPS*np.log1p(np.cumsum(np.expm1(rev/EPS),axis=-1)[...,::-1])
    return mx,sm


def losses(rho,energy):
    validate(rho,energy)
    m,s=suffix(rho)
    pos,neg=np.maximum(energy,0.),np.minimum(energy,0.)
    def avg(z):
        return z.mean(-1)
    def total(pressure, gate):
        return avg(SCALE*pressure+pos+gate*neg)
    gm=np.exp(-m/DELTA)
    gs=np.exp(-s/DELTA)
    full=(m==0.)
    return dict(old=total(rho,1.), max=total(m,1.), smooth=total(s,1.),
                gate_only=total(rho,gm), max_gate=total(m,gm), smooth_gate=total(s,gs),
                limit=total(m,full), smooth_limit=total(s,full),
                bad_suffix_count=(~full).sum(-1), soft_count=(-np.expm1(-s/DELTA)).sum(-1))


def envelope(ra,ea,rb,eb,how):
    """Extrema of loss(b) - loss(a) over one shared nonincreasing savings gate."""
    validate(ra,ea)
    validate(rb,eb)
    if ra.ndim!=1 or ra.shape!=rb.shape or how not in ("max","smooth"):
        raise ValueError("need one aligned pair")
    a=suffix(ra)[how=="smooth"]
    b=suffix(rb)[how=="smooth"]
    const=SCALE*(b-a).sum()+(np.maximum(eb,0.)-np.maximum(ea,0.)).sum()
    level,idx=np.unique(np.r_[0.,a,b],return_inverse=True)
    coeff=np.bincount(idx,weights=np.r_[0.,-np.minimum(ea,0.),np.minimum(eb,0.)])
    values=(const+np.cumsum(coeff))/len(a)
    assert len(values)==len(level)
    return float(values.min()),float(values.max())


def residence(rho):
    """Input includes T0. Return one past the horizon when there is no qualifying time."""
    safe=rho==0.
    t=np.arange(rho.shape[-1])
    first=np.where(safe,t,len(t)).min(-1)
    stay=np.where(~safe,t,-1).max(-1)+1
    kept=(first==stay)&(first<len(t))
    return first,stay,kept


def reject(fn):
    try:
        fn()
    except (ValueError,AssertionError):
        return
    raise AssertionError("negative control did not fail")


def gates():
    a=np.array([.04,0.,0.])
    reject(lambda:losses(-a,a))
    reject(lambda:losses(a,a[:2]))
    reject(lambda:losses(a,a*np.nan))
    reject(lambda:losses(a+2,a))
    reject(lambda:packet("real",0,X1).__enter__())
    # Signed efficiency discount actually rewards an increase in the service deficit.
    bad=lambda r:SCALE*r+np.exp(-r/DELTA)
    assert bad(1.e-5)<bad(0.)
    spike=.04*np.eye(3)
    zero=np.zeros_like(spike)
    m,s=suffix(spike)
    np.testing.assert_allclose(s,m,atol=1.e-14)
    np.testing.assert_allclose(s.sum(1),[.04,.08,.12])
    assert np.all(losses(spike,zero)["old"]==losses(spike,zero)["old"][0])
    assert np.all(losses(spike,zero)["max_gate"]>0.)
    d1=np.array([0.,.04,0.])
    d2=np.array([1.e-6,.04,0.])
    assert np.array_equal(suffix(d1)[0],suffix(d2)[0])
    for key in SCHEMES:
        assert losses(d1,-a)[key]<=losses(d2,-a)[key]+SIGN
    q=np.array([[0.,0.,0.],[0.,.02,0.],[.02,.02,.02],[.02,.06,0.]])
    first,stay,held=residence(q)
    np.testing.assert_array_equal(first,[0,0,3,2])
    np.testing.assert_array_equal(stay,[0,2,3,2])
    np.testing.assert_array_equal(held,[True,False,False,True])
    for v in (q, np.zeros((5,15)),np.full((1,15),np.log(2))):
        m,s=suffix(v)
        assert np.array_equal(m==0,s==0) and (np.diff(s,axis=-1)<=SIGN).all()
        assert (s>=m-SIGN).all() and (s<=m+EPS*np.log(v.shape[1])+SIGN).all()
    return dict(spikes=suffix(spike)[0].sum(-1).tolist(),signed_gate_bad=bad(1.e-5)-bad(0.))

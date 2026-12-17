"""P1c: match the unmodified P1b learners, calibrator and splits."""
from multiprocessing import get_context
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"archive/path_binding_20261214"
B = ROOT/"archive/functional_hold_p1b_20261214"
PLAN = ROOT/"experiments/protocols/GENFP_PATH_BINDING_2026-12-14.md"
sys.path.insert(0,str(ROOT/"experiments/absolute_service"))
from risk_features import TAGS, read, sha, dump

MODES = ("bag","bind")
NROW = 4
NF = 9


def bag(x):
    """Sort whole records, never sort columns independently."""
    order = np.lexsort(x.transpose(2,0,1)[::-1],axis=-1)
    return np.take_along_axis(x,order[:,:,None],axis=1)


def choose(v,mode):
    assert mode in MODES and v.shape[1]==34+NROW*NF
    if mode=="bind":
        return v
    u = v[:,34:].reshape(-1,NROW,NF)
    return np.column_stack((v[:,:34],bag(u).reshape(len(u),-1)))


def load():
    stage = read(OUT/"replayed.json")
    assert stage["hashes"][PLAN.name]==sha(PLAN)
    assert sha(B/"inputs.npz")==stage["hashes"]["inputs.npz"]
    assert sha(B/"results.json")==stage["hashes"]["results.json"]
    assert sha(OUT/"paths.npz")==stage["features"]
    with np.load(B/"inputs.npz") as packet:
        data = dict(packet)
    with np.load(OUT/"paths.npz") as packet:
        v = packet["paths"]
        post = packet["after"]
    assert v.shape==(len(data["y"]),NROW,NF)
    assert np.isfinite(v).all() and np.isfinite(post).all()
    np.testing.assert_allclose(v[:,:,8],v[:,:,2]-v[:,:,3],atol=1.e-10)
    np.testing.assert_array_equal(bag(v),bag(v[:,[2,3,1,0]]))
    data["X"] = np.column_stack((data["X"],v.reshape(len(v),-1)))
    control = choose(data["X"],"bag")
    np.testing.assert_array_equal(control[:,:34],data["X"][:,:34])
    assert np.array_equal(bag(control[:,34:].reshape(v.shape)),bag(v))
    return data,post


def main():
    # The optional pandas backend on lab is not needed for NumPy inputs.
    sys.modules["pandas"] = None
    import fit_hold_risk as fit
    del sys.modules["pandas"]
    prior = read(B/"fitted.json")["stamp"]
    assert prior["driver"]==sha(Path(fit.__file__)) and prior["params"]==fit.CFG
    assert fit.sklearn.__version__==prior["sklearn"] and np.__version__==prior["numpy"]
    data,_ = load()
    fit.RUNS = OUT/"probes"
    fit.RUNS.mkdir(exist_ok=True)
    fit.STAMP = dict(previous=prior,driver=sha(Path(__file__)),input=sha(OUT/"replayed.json"))
    fit.A, fit.select = data,choose
    jobs = [(mode,s,i) for s in (0,1) for i in range(len(TAGS)) for mode in MODES]
    tic = time.perf_counter()
    with get_context("fork").Pool(4) as pool:
        ids = list(pool.imap_unordered(fit.fit,jobs))
    assert len(set(ids))==20
    dump(OUT/"fitted.json",dict(stamp=fit.STAMP,wall_seconds=time.perf_counter()-tic,
         files={name:sha(fit.RUNS/(name+".json")) for name in sorted(ids)}))
    print("FITTED",len(ids),data["X"].shape)


if __name__=="__main__":
    main()

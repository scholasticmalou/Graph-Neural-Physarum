"""Frozen C3 wireless input, independent native-unit scoring and archive helpers."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ORIGIN = Path("/mnt/data01/Zhangxuheng/bioai_c3_dist_20261217_GyIJL9")
OUT = Path("archive/genfp_c4_wireless_external_20261217")
PROTOCOL = Path("experiments/protocols/GENFP_C4_WIRELESS_EXTERNAL_2026-12-17.md")
UP = Path("_tmp/c4w_cdu_author/wireless")
PINS = {
    "train": "473b77cbca235ab892024839b2ed7a01eb4241f854aa8a0c9a68e260602a647f",
    "valid": "aaf991c4d9fed639f2602958a5aff517c180e9db5ba1f4a629ae8eb05729ac06",
    "fresh": "f54d35b55356691fa3851bc6fddebd831d4d2721b5f623c812ad38e882fa0dda",
}


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def panel(name):
    f = ORIGIN/("held/draws.npz" if name=="fresh" else "data/"+name+".npz")
    assert sha(f)==PINS[name]
    with np.load(f) as a:
        h = a["h"].astype(np.float64)
        possible = a["feasible"].astype(bool)
        np.testing.assert_array_equal(a["p"][a["stage"]==0],1.)
        np.testing.assert_array_equal(a["ids"][a["stage"]==0],np.arange(len(h)))
    assert h.shape==(len(possible),100,100) and np.isfinite(h).all() and (h>=0).all()
    return h,possible


def score(h,p):
    """Power [case,check,tx]; h is receiver by transmitter, noise normalized to one."""
    assert p.ndim==3 and len(h)==len(p) and p.shape[-1]==100
    assert np.isfinite(p).all() and p.min()>=-1e-10 and p.max()<=1+1e-10
    g=h.copy()
    i=np.arange(100)
    g[:,i,i]=0.
    den=1+p@g.transpose(0,2,1)
    rate=np.log2(1+h[:,i,i][:,None]*p/den)
    short=np.maximum(1.5-rate[:,:,:50],0.)
    return np.stack([rate.mean(-1),short.mean(-1),short.max(-1)],-1)


def write(name,values,meta,script):
    OUT.mkdir(parents=True,exist_ok=True)
    f=OUT/(name+".npz")
    np.savez_compressed(f,**values)
    note=dict(data=sha(f),protocol=sha(PROTOCOL),script=sha(script),common=sha(__file__),
              pins=PINS,**meta)
    f.with_suffix(".json").write_text(json.dumps(note,indent=2,allow_nan=False))


def original():
    h,ok=panel("fresh")
    assert ok.sum()==231 and len(h)==512
    directory=ORIGIN/"held/fresh"
    assert sha(directory/"done.json")=="37f438c50ead2919ba066d0ffd25b1b00da2c471f5c80e6d79669bab69d94a9a"
    lock=json.loads((directory/"done.json").read_text())
    with np.load(ORIGIN/"held/draws.npz") as a:
        mask=a["stage"]==0
    arrays=dict(possible=ok)
    for tag,natives in (("credit",[175,168]),("relay",[201,196])):
        for seed,passed in enumerate(natives):
            f=directory/f"{tag}_{seed}.npz"
            assert sha(f)==lock["files"][f.name]
            with np.load(f) as a:
                path=a["power"][mask]
            assert path.shape==(512,16,100)
            s=score(h,path)
            assert (s[:,-1,2]<=1e-8).sum()==passed
            arrays[f"{tag}{seed}"]=s
    write("reused",arrays,dict(origin=sha(directory/"done.json")),__file__)


if __name__=="__main__":
    import os,sys,importlib.util,torch,scipy
    print(sys.version,torch.__version__,scipy.__version__,os.getloadavg(),len(os.sched_getaffinity(0)))
    print([x for x in ("torch_scatter","torch_geometric","wandb","jax","optax","osqp","cvxpy","shapely")
           if importlib.util.find_spec(x)])
    seen=set()
    for name in PINS:
        h,y=panel(name)
        keys={sha256(v.tobytes()).hexdigest() for v in h}
        assert not keys&seen and len(keys)==len(y)
        seen.update(keys)
        print(name,h.shape,y.sum(),h.min(),h.max())
    original()
    print("C3-D2 / D3 verified")

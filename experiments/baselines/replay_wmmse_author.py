"""Strict endpoint comparison against the uninstrumented upstream routine, not a new fit."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.coordination.wireless_external import UP, OUT, panel, sha
from experiments.coordination.wireless_admm import PM, NOISE, SOURCES, adjacency, BLOCK

DEST=Path(__file__).resolve().parents[2]/"archive/genfp_external_release_20261217"
WORK=DEST/"author_wmmse"


def replay(job):
    from core.wmmse_qos_admm import wmmse_qos_admm
    idx,h,expected,signature=job
    out=WORK/f"{idx}.json"
    if out.exists():
        old=json.loads(out.read_text())
        assert old["signature"]==signature
        return old
    torch.set_num_threads(1)
    start=perf_counter()
    with torch.no_grad():
        watts=wmmse_qos_admm(adjacency(h),NOISE,PM,100,1.5,50,ss_param=1.,bcd_iters=50,admm_iters=30)
    y=np.minimum(watts.double().numpy()/PM,1.)
    assert y.shape==expected.shape and y.min()>=0
    error=float(abs(y-expected).max())
    np.testing.assert_array_equal(y,expected)
    rec=dict(first=idx,n=len(h),max_error=error,seconds=perf_counter()-start,signature=signature)
    out.with_suffix(".next").write_text(json.dumps(rec))
    out.with_suffix(".next").replace(out)
    return rec


if __name__=="__main__":
    import sys
    sys.path.insert(0,str(UP.resolve()))
    for f,v in SOURCES.items():
        assert sha(UP/"core"/f)==v
    assert __debug__ and BLOCK==8
    torch.set_num_threads(1)
    h,_=panel("fresh")
    old=OUT/"admm.npz"
    assert sha(old)==json.loads((OUT/"manifest.json").read_text())["files"][old.name]
    with np.load(old) as f:
        expected=f["power"][:,-1]
    assert len(h)==len(expected)==512
    sig=dict(script=sha(__file__),source=SOURCES,power=sha(old))
    WORK.mkdir(parents=True,exist_ok=True)
    jobs=[(i,h[i:i+BLOCK],expected[i:i+BLOCK],sig) for i in range(0,len(h),BLOCK)]
    # Exercise the original full horizon once before distributing independent batches.
    print("gate",replay(jobs[0])["max_error"],flush=True)
    with ProcessPoolExecutor(20) as pool:
        results=[]
        for r in pool.map(replay,jobs):
            results.append(r)
            if len(results)%8==0:
                print("verified",len(results)*BLOCK,flush=True)
    (DEST/"wmmse.json").write_text(json.dumps(dict(signature=sig,graphs=sum(t["n"] for t in results),
        max_error=max(t["max_error"] for t in results),bcd=50,admm=30,bisection=40),indent=2))

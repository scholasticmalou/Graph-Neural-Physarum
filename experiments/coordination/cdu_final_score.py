"""End-of-run CPU scoring. Never read a development score to pick a cycle."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"archive/genfp_cdu_full_20261217"
SEED=1357531


def read(f):
    return json.loads(f.read_bytes())


def atomic(f,v):
    tmp=f.with_suffix(".partial")
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False))
    tmp.replace(f)


def ready(s):
    return s.get("stage")=="trained" and (s.get("completed"),s.get("dual_updates"),
                                          s.get("primal_updates"))==(2000,16000,20224)


def measure(scores,feasible):
    assert scores.shape==(len(feasible),7,3) and np.isfinite(scores).all()
    assert feasible.any()
    found=scores[:,:,2]<=1.e-8
    assert not found[~feasible].any()
    out=[]
    for n in (1,4,7):
        r=scores[:,n-1]
        eligible=found[feasible,:n]
        best=np.where(eligible,scores[feasible,:n,0],-np.inf).max(axis=1)
        out.append(dict(paid=n,total=len(scores),possible=int(feasible.sum()),
                        all_rate=float(r[:,0].mean()),all_mean_deficit=float(r[:,1].mean()),
                        last=int(eligible[:,-1].sum()),best=int(eligible.any(1).sum()),
                        at_298=int((best>=2.98).sum()),at_300=int((best>=3).sum()),
                        at_325=int((best>=3.25).sum())))
    return out


def evaluate(s):
    if not ready(s):
        raise RuntimeError("Final pair unavailable")
    import torch
    from experiments.coordination import wireless_cdu_replay as author
    from experiments.coordination.wireless_external import PINS, sha, panel, score
    from experiments.coordination.wireless_admm import PM,NOISE

    torch.set_num_threads(1)
    author.wandb.log=lambda *a,**k:None
    folder=OUT/s["result"]
    assert folder.resolve().is_relative_to((OUT/"results").resolve())
    assert folder.name=="official"
    stamp=read(OUT/"gate.json")["stamp"]
    assert stamp["data"]==sha(OUT/"data.json")
    for name,digest in stamp["sources"].items():
        assert sha(author.UP/name)==digest
    for i in range(2000):
        record=read(OUT/"history"/f"{i:04d}.json")
        assert record["cycle"]==i and np.isfinite(record["val"])
    trainer=author.load_bundle(folder)
    assert trainer.args.num_cycles==2000 and trainer.args.lr_dual_multiplier==.001
    weights={f:sha(folder/f) for f in author.FILES}

    # Reuse the exact graph representation of the original independent script test split.
    test=torch.load(OUT/"data.json",map_location="cpu",weights_only=False)["test"]
    batch,_=next(iter(author.DataLoader(author.WirelessDataset(test),batch_size=128,shuffle=False)))
    a=batch.weighted_adjacency_l.double().numpy()
    h=(a[:,:100,100:]+a[:,100:,:100].transpose(0,2,1)).transpose(0,2,1)*PM/NOISE
    torch.manual_seed(SEED)
    start=time.monotonic()
    with torch.no_grad():
        outputs=trainer.unroll_DA(data=batch)
    test_s=time.monotonic()-start
    p=torch.stack([x[1].view(128,100) for x in outputs],1).double().numpy()/PM
    assert p.shape==(128,7,100) and p.min()>=0 and p.max()<=1+5e-8
    p=np.minimum(p,1.)
    test_scores=score(h,p)
    rates=torch.stack([x[2].view(128,100) for x in outputs],1).double().numpy()
    np.testing.assert_allclose(rates.mean(2),test_scores[:,:,0],atol=1e-5)

    h,feasible=panel("fresh")
    xs,ys,times=[],[],[]
    for i in range(0,len(h),32):
        x,y,info=author.replay(trainer,h[i:i+32],SEED+i)
        xs.append(x)
        ys.append(y)
        times.append(info)
    y=np.concatenate(ys)
    assert y.shape==(512,7,3) and feasible.sum()==231
    metrics=measure(y,feasible)
    path=OUT/"final_arrays.npz"
    np.savez_compressed(path,project_power=np.concatenate(xs),project_scores=y,feasible=feasible,
                        script_test_power=p,script_test_scores=test_scores)
    assert weights=={f:sha(folder/f) for f in author.FILES}
    report=dict(weight=weights,stamp=stamp,seed=SEED,project_input=PINS["fresh"],project=metrics,
                script_test=dict(n=128,rate=float(test_scores[:,-1,0].mean()),
                                 deficit=float(test_scores[:,-1,1].mean()),seconds=test_s),
                project_cpu_times=times,arrays=sha(path),script=sha(__file__),adapter=sha(author.__file__),
                utc=datetime.now(timezone.utc).isoformat())
    atomic(OUT/"final_scores.json",report)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--watch",action="store_true")
    args=parser.parse_args()
    while True:
        s=read(OUT/"status.json")
        if ready(s):
            evaluate(s)
            return
        if not args.watch or s["stage"] not in ("start","training","gate"):
            raise RuntimeError("No complete author run, no scoring.")
        atomic(OUT/"scoring_status.json",dict(state="waiting",pid=os.getpid(),completed=s.get("completed",0)))
        time.sleep(60)


if __name__=="__main__":
    assert __debug__
    try:
        main()
    except BaseException:
        atomic(OUT/"scoring_status.json",dict(state="blocked",error=traceback.format_exc()))
        raise
    atomic(OUT/"scoring_status.json",dict(state="complete"))

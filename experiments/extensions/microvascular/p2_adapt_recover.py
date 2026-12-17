"""Resume a stopped seed only, retaining the original seal and separate precision receipt."""
import argparse
from pathlib import Path

from p2_adapt import HOME, TRAIN, JOBS, sha, save, read, torch, state
from p2_adapt_fit import train, load
from p2_balance_precision import checked


def recover(arm,seed):
    assert (arm,seed) in JOBS
    name = arm+str(seed)
    folder = TRAIN/name
    progress = folder/"resume.pt"
    saved = torch.load(progress,weights_only=True,map_location="cpu")
    assert not (folder/"done.json").exists()
    assert read(folder/"history.json")==saved["log"]
    cert = dict(stopped_at=len(saved["log"]),resume=sha(progress),model=state(saved["state"]),
                training=sha(HOME/"p2_adapt_fit.py"),repair=sha(HOME/"p2_balance_precision.py"),
                worker=sha(Path(__file__)))
    print("RESUME",name,cert,flush=True)
    with checked() as log:
        try:
            result = train((arm,seed))
        finally:
            save(folder/"refinement.json",dict(**cert,corrections=log))
    assert log and all(d["corrected"]<1e-8 and d["flow_vs_60digits"]<1e-8 for d in log)
    net,_,_=load(arm,seed)
    print("COMPLETED",result,state(net.state_dict()),len(log))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("seed",type=int)
    args=p.parse_args()
    recover(args.arm,args.seed)

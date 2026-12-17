"""Historical regression gate; reads only U13/U11 synthetic linear fixtures."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.baselines.score_linear import INPUTS, U11_INDEX, verified
from experiments.transfer.linear_stress import cases, design, load, mirror, sha256_file
from experiments.unification.replay_release import case, compare


@torch.no_grad()
def verify(u13,u11,models,inputs):
    torch.set_num_threads(1)
    idx = json.loads(verified(u13/"index.json", INPUTS).read_bytes())["files"]
    historical = json.loads(verified(u11/"complete.json", U11_INDEX).read_bytes())["files"]
    checked, err = 0, 0.
    for name in sorted(idx):
        if not name.startswith(("elec","paired")):
            continue
        meta = json.loads(verified(u11/(name+".json"), historical[name]).read_bytes())
        data = torch.load(verified(u13/(name+".pt"), idx[name]), weights_only=True, map_location="cpu")
        with np.load(verified(u11/(name+".npz"), meta["data"])) as ref:
            for block, fixture in data["blocks"].items():
                ds, task = case(data["kind"],block,fixture)
                for method in ("MD","BT"):
                    x,take,j,_ = mirror(ds,task,method=="BT")
                    old = ref[f"{block}/{method}/x"]
                    np.testing.assert_allclose(x.numpy(),old,atol=1.e-10,rtol=1.e-9)
                    np.testing.assert_array_equal(take.numpy(),ref[f"{block}/{method}/take"])
                    np.testing.assert_allclose(j.numpy(),ref[f"{block}/{method}/j"],atol=1.e-10,rtol=1.e-9)
                    err = max(err, float(np.max(np.abs(x.numpy()-old))))
                for seed in (0,1):
                    out = design(load(models,seed,"cpu"),ds,task)
                    check = compare(out,fixture["truth"][seed],15)
                    err = max(err,check["x_max"])
                checked += len(ds.initial)
    assert checked == 768
    live = list(cases(inputs))
    assert sum(len(p[0].initial) for _,_,p in live)==394
    return dict(passed=True, configs=checked, methods=4, snapshots=checked*4*16, max_share_error=err,
                inputs=sha256_file(inputs), script=sha256_file(Path(__file__).with_name("linear_stress.py")),
                u13=INPUTS, u11=U11_INDEX, prepared=len(live))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("u13","u11","models","inputs","result"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    data = verify(args.u13,args.u11,args.models,args.inputs)
    with args.result.open("x") as f:
        json.dump(data,f,indent=2)
    print(data)

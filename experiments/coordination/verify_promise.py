"""Reproduce the frozen P check on validation only."""
from pathlib import Path
import argparse
import numpy as np
import torch

from .policy_c3 import Coordinator
from .evaluate_c3 import metrics, replay
from .value_credit import run as base
from .promise import run
from .report_c3 import save


@torch.no_grad()
def evaluate(root, old):
    torch.set_num_threads(1)
    with np.load(old/"data"/"valid.npz") as f:
        x = torch.from_numpy(f["p"])
        ids = f["ids"]
        h = torch.from_numpy(f["h"][ids])
        flags = f["feasible"][ids]
        stage = f["stage"]
    data = []
    for seed in (0,1):
        model = Coordinator().double()
        path = root/"credit"/f"use_post_net_{seed}"/"last.pt"
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
        model.eval()
        original = base(h,x,"use_post_net",model,trace=True)
        for mode in ("use","floor","joint"):
            trial = original if mode=="use" else run(h,x,mode+"_post_net",model,trace=True)
            np.testing.assert_allclose(original[1][stage>0],trial[1][stage>0],atol=1e-8,rtol=0)
            rates,p,d = [v.numpy() for v in trial]
            replay(h.numpy(),p,rates)
            fields = metrics(rates,p,d)
            for j, i in enumerate(ids):
                data.append(dict(draw=i,stage="ABC"[stage[j]],seed=seed,mode=mode,
                                 possible=int(flags[j]),**{k:float(v[j]) for k,v in fields.items()}))
    save(root/"promise_valid.csv",data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("old",type=Path)
    args = parser.parse_args()
    evaluate(args.root,args.old)

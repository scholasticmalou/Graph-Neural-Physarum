"""Independent validation only: post-hoc release depth of a failed legal sequence."""
from pathlib import Path
import argparse

import numpy as np
import torch

from .policy_c3 import Coordinator, C, TARGET, GAMMA
from .response_price import run
from .value_credit import run as reference
from .report_c3 import save


@torch.no_grad()
def replay(data,folder):
    with np.load(data/"data"/"valid.npz") as f:
        j = (f["stage"]==0)&f["feasible"][f["ids"]]
        ids = f["ids"][j]
        h = f["h"][ids]
        x = f["p"][j]
    cross = h.copy()
    i = np.arange(h.shape[-1])
    cross[:,i,i] = 0.
    diag = np.diagonal(h,axis1=1,axis2=2)
    logs = []
    for mode in ("use_post_net","credit","both"):
        for seed in (0,1):
            base = data.parent/"genfp_c3_refresh_20261217"/"credit" if mode=="use_post_net" else folder/"distributed"
            net = Coordinator().double()
            weights = torch.load(base/f"{mode}_{seed}"/"last.pt",map_location="cpu",weights_only=True)
            net.load_state_dict(weights["model"])
            net.eval()
            fn = reference if mode=="use_post_net" else run
            r,p,_ = fn(torch.from_numpy(h),torch.from_numpy(x),mode,net,trace=True)
            rates = r.numpy()
            deficit = np.maximum(0.,TARGET-rates[:,:,:C])
            t7 = deficit[:,7].max(1) <= 1.e-8
            final = p[:,-1].numpy().copy()
            depth = np.full(len(ids),-1)
            for k in range(16):
                base = 1.+(cross@final[...,None])[...,0]
                check = np.log2(1+final*diag/base)[:,:C]
                if not k:
                    np.testing.assert_allclose(check,rates[:,-1,:C],atol=1.e-10)
                depth[(depth<0)&(check.min(1)>=TARGET-1e-8)] = k
                final[:,:C] = np.minimum(final[:,:C],GAMMA*base[:,:C]/diag[:,:C])
                final[:,C:] = 0.
            for j,i in enumerate(ids):
                logs.append(dict(mode=mode,seed=seed,draw=i,T7=t7[j],moves_to_recover=depth[j],
                                 shortfall=deficit[j,-1].max(),area=deficit[j,1:].mean(1).sum()))
            print(mode,seed,"T7",int(sum(t7)),"last",sum(depth==0),
                  "one",sum(depth==1),"two_plus",sum(depth>=2),"none",sum(depth<0))
    save(folder/"release_depth.csv",logs)


if __name__=="__main__":
    torch.set_num_threads(1)
    cli = argparse.ArgumentParser()
    cli.add_argument("old",type=Path)
    cli.add_argument("new", type=Path)
    args = cli.parse_args()
    replay(args.old,args.new)

"""Wireless non-transport check on development splits, no new data or weight updates."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .audit_marginal import inputs, model, fork, Opportunity, Refresh
from .direction_gate import rates
from .decision_audit import C, TARGET
from .prepare_c3 import digest
from .stop_states import signals, save, ROOT


@torch.no_grad()
def extract(label, lock):
    tick=perf_counter()
    path=Path("data")/f"{label}.npz"
    with np.load(path) as data:
        h=torch.from_numpy(data["h"])
        x0=torch.from_numpy(data["p"][data["stage"]==0])
    arrays = {}
    scene=Refresh(h)
    route=Opportunity.from_actions(-scene.k,torch.ones_like(x0))
    for seed in (0,1):
        net=model(seed,"cpu",lock)
        x=x0
        path0, vectors=[x], []
        state=None,torch.zeros_like(x[:,:C]),scene.observe(x)[2]
        for step in range(15):
            result,sent,m,_=fork(scene,route,net,x,*state)
            dx,hidden=result[1]
            obs=scene.observe(x)
            y=x+dx
            vectors.append(signals(x,y,hidden.reshape(len(x),x.shape[1],-1),
                                   torch.ones_like(x,dtype=torch.bool),obs[1][:,:C]-TARGET,
                                   torch.ones_like(m,dtype=torch.bool)))
            state=hidden,sent,m
            x=y
            path0.append(x)
        raw=torch.stack(path0,1).numpy()
        old=Path(f"marginal/{label}_{seed}.npz")
        assert digest(old)==json.loads(old.with_suffix(".json").read_text())["sha"]
        with np.load(old) as prev:
            np.testing.assert_allclose(raw,prev["path"],rtol=0.,atol=1.e-7)
        actual=rates(h.numpy(),raw)
        name=f"{label}/{seed}/"
        arrays[name+"features"]=torch.stack(vectors,1).numpy()
        arrays[name+"p"]=actual.mean(-1)
        arrays[name+"ok"]=actual[:,:,:C].min(2)>=TARGET-1.e-8
    items=[dict(case=f"{label}/{i}",task="W",graph=f"{label}/{i}") for i in range(len(h))]
    save(ROOT/label,arrays,dict(blocks=[dict(block=label,items=items)],source=digest(path),
         radio=digest(Path(__file__)),seconds=perf_counter()-tick,
         models=[digest(Path(f"distributed/credit_{s}/last.pt")) for s in (0,1)]))


if __name__=="__main__":
    torch.set_num_threads(1)
    ROOT.mkdir(exist_ok=True,parents=True)
    lock=inputs()
    for label in ("train","valid"):
        extract(label,lock)
        print(label,flush=True)

"""C4-A: use two native frozen D3 proposals, no retrospective LP direction."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .action_views import save, views, digest
from .audit_marginal import fork, model, Opportunity, Refresh
from .decision_audit import TARGET, C
from .direction_gate import rates
from .equal_future import align
from .fork_wireless import replay
from .stop_states import signals, ROOT as PREVIOUS


def tangent(scene, x, candidates):
    interference, rate, _ = scene.observe(x)
    step = candidates-x
    noise = (scene.cross @ step.permute(1,2,0)).permute(2,0,1)
    signal = scene.direct*step
    dr = ((noise+signal)/(interference+scene.direct*x)-noise/interference)/np.log(2.)
    slopes = -dr.mean(2)/rate.mean(1)
    return rate[:,:C]-TARGET, (rate+dr)[:,:,:C]-TARGET, slopes


def trial(h, ref, nets, seed, start, t):
    scene = Refresh(torch.from_numpy(h))
    x = torch.from_numpy(start)
    route = Opportunity.from_actions(-scene.k,torch.ones_like(x))
    states = [(None, torch.zeros_like(x[:,:C]), scene.observe(x)[2])]*2
    for j in range(t):
        np.testing.assert_allclose(x.numpy(),ref[:,j],rtol=0.,atol=1e-7)
        moves, pending = [], []
        for net,state in zip(nets, states):
            out, sent, m, _ = fork(scene,route,net,x,*state)
            dx,hidden = out[1]
            moves.append(x+dx)
            pending.append((hidden,sent,m))
        states = pending
        if j<t-1:
            x = moves[seed]
    first, scale = align(x.expand(2,-1,-1),torch.stack(moves))
    np.testing.assert_allclose(moves[seed].numpy(),ref[:,t],rtol=0.,atol=1e-7)
    both = first[[seed,1-seed]]
    torch.testing.assert_close((both[0]-x).abs().sum(1),(both[1]-x).abs().sum(1),
                               atol=1e-9,rtol=0.)
    hidden = states[seed][0].reshape(len(x),x.shape[1],-1)
    m, pred, slopes = tangent(scene,x,both)
    valid = torch.ones_like(m,dtype=torch.bool)
    data = views(x,both,hidden,m,valid,pred,slopes)
    data["O"] = signals(x,moves[seed],hidden,torch.ones_like(x,dtype=torch.bool),m,valid)
    raw = {k:v.numpy() for k,v in data.items()}
    raw["scale"] = scale[seed,:,0].numpy()
    # Fix the driver's write (including its message) on both paths at the fork.
    path = replay(scene,route,nets[seed],both,states[seed],t,False)
    unchanged = raw["scale"]==1.
    np.testing.assert_allclose(path[0,unchanged],ref[unchanged,t:],rtol=0.,atol=1e-7)
    assert path.min()>=-1e-10 and path.max()<=1+1e-10
    steps = np.diff(path,axis=2,prepend=np.broadcast_to(x.numpy()[None,:,None],path[:,:,:1].shape))
    assert steps.max()<=1e-10 and abs(steps).sum(-1).max()<=10+1e-8
    rate = np.stack([rates(h,p) for p in path])
    gap = np.maximum(TARGET-rate[:,:,:,:C],0.).max(3)
    raw["track"] = np.stack([-rate.mean(3),gap<=1e-8,gap],-1)
    return raw


@torch.no_grad()
def extract(label):
    torch.set_num_threads(1)
    tick = perf_counter()
    old = json.loads((PREVIOUS/(label+".json")).read_bytes())
    source = Path("data")/(label+".npz")
    assert digest(source)==old["source"]
    lock = json.loads(Path("held/lock.json").read_text())
    nets = [model(i,"cpu",lock) for i in (0,1)]
    assert old["models"]==[digest(Path(f"distributed/credit_{s}/last.pt")) for s in (0,1)]
    with np.load(source) as a:
        h = a["h"]
        x = a["p"][a["stage"]==0]
    n = len(x)
    assert n==len(h)==len(old["blocks"][0]["items"])
    arrays = {}
    bill = dict(unchanged=0, net=0, tangent=0, suffix_checks=0)
    for seed in range(2):
        parent = Path(f"marginal/{label}_{seed}.npz")
        assert digest(parent)==json.loads(parent.with_suffix(".json").read_bytes())["sha"]
        with np.load(parent) as a:
            ref = a["path"]
        p = f"{label}/{seed}/"
        baseline = rates(h,ref)
        arrays[p+"p"] = -baseline.mean(2)
        arrays[p+"ok"] = baseline[:,:,:C].min(2)>=TARGET-1e-8
        for t in (1,5):
            data = [trial(h[i:i+64],ref[i:i+64],nets,seed,x[i:i+64],t)
                    for i in range(0,n,64)]
            for k in data[0]:
                arrays[p+f"{t}/{k}"] = np.concatenate([z[k] for z in data],axis=int(k=="track"))
            bill["unchanged"] += int((arrays[p+f"{t}/scale"]==1.).sum())
            bill["net"] += n*(2*t+2*(15-t))
            bill["tangent"] += 2*n
            bill["suffix_checks"] += 2*n*(16-t)
    save(label,__file__,arrays,dict(blocks=old["blocks"],source=old["source"],models=old["models"],
                                  bill=bill,seconds=perf_counter()-tick))
    return label,bill


if __name__=="__main__":
    with ProcessPoolExecutor(2) as pool:
        for item in pool.map(extract,["valid","train"]):
            print(item,flush=True)

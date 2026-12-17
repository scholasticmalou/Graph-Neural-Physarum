"""C4-F: same first cost in resources, better immediate service-preserving direction."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import torch

from .audit_marginal import inputs, model, fork, Opportunity, Refresh, PANELS
from .decision_audit import TARGET, C
from .direction_gate import lp_direction, check, rates
from .equal_future import align, pack, report
from .verify_delayed import earliest_lock
from .prepare_c3 import digest

OUT = Path("archive/genfp_c4_fork_20261217/wireless")
PROTOCOL = Path("experiments/protocols/GENFP_C4_FORK_2026-12-17.md")


def replacement(h,x,y,cap):
    target = np.minimum(TARGET,rates(h,y[None])[0,:C])
    delta,_ = lp_direction(h,y,x-cap,x,target)
    trial = np.clip(y+np.exp2(-np.arange(5))[:,None]*delta,x-cap,x)
    valid,gain,err = check(h,x,y,cap,trial,C)
    valid &= err<1.e-9
    best = np.where(valid,gain,-np.inf).argmax()
    return trial[best] if valid[best] and gain[best]>1.e-8 else y


def advance(scene,route,net,x,state):
    result, sent, m, _ = fork(scene,route,net,x,*state)
    dx, history = result[1]
    return x+dx,(history,sent,m)


def replay(scene,route,net,first,history,t,sync):
    paths = [first]
    mem = [history,history]
    for _ in range(t,15):
        nxt = []
        for i in (0,1):
            p,mem[i] = advance(scene,route,net,paths[-1][i],mem[i])
            nxt.append(p)
        y = torch.stack(nxt)
        if sync:
            y, scale = align(paths[-1],y)
            mem = [(h,s*scale[i],m) for i,(h,s,m) in enumerate(mem)]
        paths.append(y)
    return torch.stack(paths,2).numpy()


@torch.no_grad()
def trial(h,p,net,ref,t):
    ht,x = torch.from_numpy(h),torch.from_numpy(p)
    scene = Refresh(ht)
    route = Opportunity.from_actions(-scene.k,torch.ones_like(x))
    mem = (None,torch.zeros_like(x[:,:C]),scene.observe(x)[2])
    for _ in range(t-1):
        x,mem = advance(scene,route,net,x,mem)
    y,state = advance(scene,route,net,x,mem)
    np.testing.assert_allclose(y.numpy(),ref[:,t],atol=1e-7,rtol=0)
    cap = scene.capacity(x,scene.observe(x),"slack")
    other = np.stack([replacement(*item) for item in zip(h,x.numpy(),y.numpy(),cap.numpy())])
    first = torch.stack([y,torch.from_numpy(other)])
    paired = replay(scene,route,net,first,state,t,True)
    natural = replay(scene,route,net,first,state,t,False)
    np.testing.assert_allclose(natural[0],ref[:,t:],atol=1.e-7,rtol=0.)
    seq = np.concatenate([np.broadcast_to(x.numpy()[None,:,None],paired[:,:,:1].shape),paired],2)
    r = np.stack([rates(h,q) for q in seq])
    r_free = np.stack([rates(h,q) for q in natural])
    full = np.concatenate([np.stack([ref[:,:t]]*2),paired],2)
    locks = np.stack([earliest_lock(h,q) for q in full])
    gaps = np.maximum(TARGET-r[...,:C],0.)
    data = pack(seq,-r.mean(-1),gaps,1.e-8,np.full(len(p),1.e-8))
    assert not data["dom"][0,:,1].any()
    assert np.max(gaps[1,:,1]-gaps[0,:,1])<=1.e-8
    for path, rate in ((seq,r),(natural,r_free)):
        assert path.min()>=-1.e-10 and path.max()<=1.+1.e-10
        assert abs(np.diff(path,axis=2)).sum(-1).max()<=10+1e-8
        ok = rate[...,:C]>=TARGET-1.e-8
        assert not (ok[:,:,:-1]&~ok[:,:,1:]).any()
    data.update(locks=locks,free_rate=r_free[:,:,-1].mean(-1),
                free_last=r_free[:,:,-1,:C].min(-1)>=TARGET-1.e-8,
                free_gap=np.maximum(TARGET-r_free[:,:,-1,:C],0).mean(-1))
    return data


def work(job):
    panel,seed,lock = job
    tick=perf_counter()
    torch.set_num_threads(1)
    net=model(seed,"cpu",lock)
    path = PANELS[panel]
    with np.load(path) as inputs0:
        h = inputs0["h"]
        x = inputs0["p"][inputs0["stage"]==0]
        valid = inputs0["feasible"]
    parent = Path(f"marginal/{panel}_{seed}.npz")
    assert json.loads(parent.with_suffix(".json").read_text())["sha"]==digest(parent)
    with np.load(parent) as old:
        ref = old["path"]
    items, data = [], {}
    for t in (1,5):
        batches = [trial(h[j:j+64],x[j:j+64],net,ref[j:j+64],t) for j in range(0,len(x),64)]
        for k in batches[0]:
            values = [b[k] for b in batches]
            axis = 0 if k in ("eps","contrast") else 1
            data[f"{t}/{k}"] = np.concatenate(values,axis) if k!="tol" else values[0]
        for j,batch in enumerate(batches):
            for record in report(batch):
                i = record["row"]
                idx = j*64+i
                items.append(dict(source=panel,seed=seed,t=t,draw=idx,possible=int(valid[idx]),
                    lock0=int(batch["locks"][0,i]), lock1=int(batch["locks"][1,i]),
                    free0=int(batch["free_last"][0,i]),free1=int(batch["free_last"][1,i]),
                    **{k:v.item() if hasattr(v,"item") else v for k,v in record.items()}))
    dest=OUT/f"{panel}_{seed}.npz"
    np.savez_compressed(dest,**data)
    meta=dict(panel=panel,seed=seed,seconds=perf_counter()-tick,sha=digest(dest),
              script=digest(Path(__file__)),protocol=digest(PROTOCOL),archive=digest(parent),
              inputs=digest(path),common=digest(Path(__file__).with_name("equal_future.py")),
              weight=lock["hashes"][f"distributed/credit_{seed}/last.pt"])
    dest.with_suffix(".json").write_text(json.dumps(dict(meta=meta,rows=items),allow_nan=False))
    return meta


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    lock=inputs()
    with ProcessPoolExecutor(4) as pool:
        for info in pool.map(work,[(p,i,lock) for p in ("valid","train") for i in (0,1)]):
            print(info,flush=True)

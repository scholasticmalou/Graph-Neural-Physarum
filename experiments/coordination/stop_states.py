"""Replay the original signed development states and read pre-verification features."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path("archive/genfp_c4_stop_20261217")
PROTOCOL = Path("experiments/protocols/GENFP_C4_STOP_2026-12-17.md")


def signals(x, proposal, hidden, active, margin, valid):
    """Pool without using the order or identity of resources and service objects."""
    weight = active.double()/active.sum(1, True).clamp_min(1)
    move = (proposal-x).abs()
    fraction = move/move.sum(1,True).clamp_min(1.e-15)
    center = (weight[...,None]*hidden).sum(1)
    spread = (weight[...,None]*(hidden-center[:,None]).square()).sum(1).sqrt()
    via_motion = (fraction[...,None]*hidden).sum(1)
    soft = margin/torch.hypot(margin,torch.ones_like(margin))
    least = soft.masked_fill(~valid,torch.inf).amin(1).masked_fill(~valid.any(1),0.)
    n = valid.sum(1).clamp_min(1)
    obs = torch.stack((least,(soft*valid).sum(1)/n,(-soft).relu().masked_fill(~valid,0.).sum(1)/n,
                       ((margin<0)&valid).sum(1)/n),1)
    motion = torch.stack((move.sum(1),move.amax(1),fraction.square().sum(1),
                          (fraction*x).sum(1),((x<proposal)&active).sum(1)/active.sum(1)),1)
    return torch.cat((obs,motion,center,spread,via_motion),1)


@torch.no_grad()
def replay(job):
    import fork_transport as ft
    torch.set_num_threads(1)
    t0=perf_counter()
    arrays,records={},[]
    name,source,kind,_=job
    models=[ft.load(ft.SERVICE/"models",s,"cpu") for s in (0,1)]
    for key,ds,task,fixture,items in ft.streams(job):
        for seed,model in enumerate(models):
            x = ds.initial
            hidden = None
            truth = fixture["truth"][seed]
            observed = []
            for t in range(16):
                ds.chart.require_feasible(x)
                obs = ds.observe(x,reference=t<15)
                if not t:
                    first = obs
                cost,margin,success = task.score(obs,first)
                np.testing.assert_allclose(x.numpy(),truth["x"][t].numpy(),atol=1.e-9,rtol=1.e-8)
                np.testing.assert_allclose(cost.numpy(),truth["j"][t].numpy(),atol=1.e-8,rtol=1.e-8)
                assert torch.equal(margin>=0,truth["ok"][t])
                if t==15:
                    break
                eq=task.policy_input(obs)
                y,hidden,_ = model(eq,ds.chart,x,hidden)
                observed.append(signals(x,y,hidden.hidden,ds.chart.edge_mask,
                                        eq.service.margin(eq.state,True),eq.service.mask))
                x=y
            prefix=f"{key}/{seed}/"
            arrays[prefix+"features"]=torch.stack(observed,1).numpy()
            arrays[prefix+"p"]=truth["j"].T.numpy()
            arrays[prefix+"ok"]=truth["ok"].T.numpy()
        records.append(dict(block=key,items=[{k:r[k] for k in ("task","case","graph")} for r in items]))
    save(ROOT/name,arrays,dict(blocks=records,source=ft.sha(source),device="cpu",
         models=[ft.sha(ft.SERVICE/f"models/genfp_shared_seed{s}.pt") for s in (0,1)],
         seconds=perf_counter()-t0))
    return name


def save(path,arrays,extra):
    from hashlib import sha256
    assert all(np.isfinite(v).all() for v in arrays.values())
    np.savez_compressed(path.with_suffix(".npz"),**arrays)
    digest=lambda p:sha256(p.read_bytes()).hexdigest()
    meta=dict(protocol=digest(PROTOCOL),extractor=digest(Path(__file__)),
              sha=digest(path.with_suffix(".npz")),**extra)
    path.with_suffix(".json").write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    import sys
    import fork_transport as ft
    ft.INPUT,ft.SERVICE = map(Path,sys.argv[1:])
    ROOT.mkdir(exist_ok=True,parents=True)
    jobs = sorted([j for j in ft.tasks(False) if j[0].startswith(("elec","micro"))],
                  key=lambda j:-j[1].stat().st_size)
    assert len(jobs)==16
    with ProcessPoolExecutor(9) as pool:
        print(list(pool.map(replay,jobs)))

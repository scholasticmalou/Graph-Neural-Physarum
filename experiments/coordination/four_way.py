"""Post-hoc T1 control: same first state and common volume across both continuations."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

import fork_transport as ft
from equal_future import align


@torch.no_grad()
def one(job):
    torch.set_num_threads(1)
    tick = time.monotonic()
    name,_,source,_ = job
    origin = ft.OUT/source/name
    doc = json.loads(origin.with_suffix(".json").read_bytes())
    assert doc["sha"]==ft.sha(origin.with_suffix(".npz"))
    models = [ft.load(ft.SERVICE/"models",s,"cpu") for s in (0,1)]
    arrays = {}
    bill = dict(loaded=0,references=0)
    with np.load(origin.with_suffix(".npz")) as archive:
        for block,ds,task,fixture,meta in ft.streams(job):
            init = ds.initial
            start,eq = ft.field(ds,task,init,True,bill)
            first = torch.from_numpy(archive[f"{block}/0/1/first"])
            x = torch.cat([first,first])
            hist = []
            for s in range(2):
                _,written,_ = models[s](eq,ds.chart,init,None)
                hist.extend(ft.write(eq,written,init,y) for y in first)
            lengths = [(x-init).abs().sum(-1)]
            scores = []
            for t in range(1,16):
                obs, forecasts, y, result = [], [], [], []
                for i,point in enumerate(x):
                    state,inp = ft.field(ds,task,point,t<15,bill)
                    cost,gap = ft.details(task,state,start)
                    ok = gap.amax(1)<=inp.service.tolerance
                    result.append(torch.stack([cost,ok.double(),gap.amax(1)],-1))
                    obs.append(inp)
                    if t<15:
                        move,memory,_ = models[i//2](inp,ds.chart,point,hist[i])
                        y.append(move)
                        forecasts.append(memory)
                scores.append(torch.stack(result))
                if t<15:
                    updated,_ = align(x,torch.stack(y))
                    hist = [ft.write(obs[i],forecasts[i],x[i],updated[i]) for i in range(4)]
                    lengths.append((updated-x).abs().sum(-1))
                    x = updated
            vol = torch.stack(lengths,2).numpy()
            values = torch.stack(scores,2).numpy()
            assert np.max(abs(vol-vol[:1]))<1.e-9
            np.testing.assert_allclose(values[:2,:,0],values[2:,:,0],atol=1.e-9)
            np.testing.assert_allclose(values[:2,:,0,0],archive[f"{block}/0/1/cost"][:,:,1],atol=1e-9)
            arrays[block+"/volume"] = vol
            arrays[block+"/state"] = values
            arrays[block+"/last"] = x.numpy()
    dest = ft.OUT/"four"/name
    np.savez_compressed(dest.with_suffix(".npz"), **arrays)
    doc = dict(bill=bill,script=ft.sha(Path(__file__)),origin=doc["sha"],
               elapsed=time.monotonic()-tick,sha=ft.sha(dest.with_suffix(".npz")))
    dest.with_suffix(".json").write_text(json.dumps(doc))
    return name


if __name__=="__main__":
    ft.INPUT,ft.SERVICE = map(Path,sys.argv[1:])
    (ft.OUT/"four").mkdir(exist_ok=True)
    jobs = [j for j in ft.tasks(False) if j[0].startswith(("elec","micro_M"))]
    assert len(jobs)==9
    with ProcessPoolExecutor(9) as pool:
        print(list(pool.map(one,jobs)))

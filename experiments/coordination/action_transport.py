"""C4-A: teacher-force both proposal histories; independently follow the chosen move."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from action_views import save, views
from equal_future import align
import fork_transport as ft
from stop_states import signals


def follow(ds, task, start, model, x, memory, bill):
    states = []
    for j in range(5,16):
        obs, eq = ft.field(ds, task, x, j<15, bill)
        cost, gap = ft.details(task, obs, start)
        worst = gap.amax(1)
        states.append(torch.stack((cost, (worst<=eq.service.tolerance).double(), worst), 1))
        if j<15:
            x, memory, _ = model(eq, ds.chart, x, memory)
            bill["net"] += len(x)
    return torch.stack(states, 1).numpy()


def check_prefix(ds, task, truth, nets, driver, raw, free, key, arrays, bill):
    x = ds.initial
    histories = [None, None]
    for j in range(5):
        obs, eq = ft.field(ds, task, x, True, bill)
        if not j:
            start = obs
        cost, margin, _ = task.score(obs, start)
        torch.testing.assert_close(x, truth["x"][j], rtol=1e-8, atol=1e-9)
        torch.testing.assert_close(cost, truth["j"][j], rtol=1e-8, atol=1e-8)
        assert torch.equal(margin>=0, truth["ok"][j])
        steps = [net(eq,ds.chart,x,h) for net,h in zip(nets,histories)]
        bill["net"] += 2*len(x)
        y, pending, _ = steps[driver]
        if j in (0,4):
            prefix = f"{key}/{driver}/{j+1}/"
            both, scale = align(x.expand(2,-1,-1),torch.stack([s[0] for s in steps]))
            np.testing.assert_allclose(both.numpy(),raw[prefix+"first"],atol=1e-10,rtol=1e-8)
            order = [driver, 1-driver]
            choices = both[order]
            r = eq.response
            pulses = [r.pulse(a-x) for a in choices]
            response = r.forward(*pulses)
            bill["pair_columns"] += 2*len(x)
            m = eq.service.margin(eq.state,True)
            mask = eq.service.mask
            pred = torch.stack([eq.service.margin(eq.estimate(d),True) for d in response])
            slopes = torch.stack([eq.slope(p,d) for p,d in zip(pulses,response)])
            features = views(x,choices,pending.hidden,m,mask,pred,slopes)
            features["O"] = signals(x,y,pending.hidden,ds.chart.edge_mask,m,mask)
            for k,v in features.items():
                arrays[prefix+k] = v.numpy()
            arrays[prefix+"scale"] = scale[driver,:,0].numpy()
            if j==0:
                path = free[prefix+"track"][order]
            else:
                trajectories = []
                for a,d in zip(choices,response):
                    history = ft.History(pending.hidden,pending.margin,eq.service.margin(eq.estimate(d)))
                    trajectories.append(follow(ds,task,start,nets[driver],a,history,bill))
                path = np.stack(trajectories)
            np.testing.assert_allclose(path[:,:,0,0],raw[prefix+"cost"][order,:,1],rtol=1e-8,atol=1e-9)
            np.testing.assert_array_equal(path[:,:,0,1],raw[prefix+"ok"][order,:,1])
            unchanged = scale[driver,:,0].numpy()==1.
            np.testing.assert_allclose(path[0,unchanged,:,0],truth["j"][j+1:].T.numpy()[unchanged],
                                       rtol=1e-7,atol=1.e-8)
            np.testing.assert_array_equal(path[0,unchanged,:,1],truth["ok"][j+1:].T.numpy()[unchanged])
            bill["unchanged"] += int(unchanged.sum())
            arrays[prefix+"track"] = path
        if j<4:
            histories[driver] = pending
            histories[1-driver] = ft.write(eq,steps[1-driver][1],x,y)
            bill["shadow_columns"] += len(x)
            x = y


@torch.no_grad()
def extract(job):
    torch.set_num_threads(1)
    name,src,source,_ = job
    tick = perf_counter()
    bill = dict(net=0,loaded=0,references=0,pair_columns=0,shadow_columns=0,unchanged=0)
    nets = [ft.load(ft.SERVICE/"models",s,"cpu") for s in (0,1)]
    blocks, arrays = [],{}
    original, suffix = [ft.OUT/f/(name+".npz") for f in (source,"free")]
    for p in (original,suffix):
        assert ft.sha(p)==json.loads(p.with_suffix(".json").read_bytes())["sha"]
    assert json.loads(suffix.with_suffix(".json").read_bytes())["parent"]==ft.sha(original)
    with np.load(original) as raw, np.load(suffix) as free:
        for key,ds,task,fixture,items in ft.streams(job):
            for seed,truth in enumerate(fixture["truth"] if isinstance(fixture["truth"],list)
                                        else [fixture["truth"][s] for s in range(2)]):
                check_prefix(ds,task,truth,nets,seed,raw,free,key,arrays,bill)
                arrays[f"{key}/{seed}/p"] = truth["j"].T.numpy()
                arrays[f"{key}/{seed}/ok"] = truth["ok"].T.numpy()
            blocks.append(dict(block=key,items=[{k:r[k] for k in ("task","case","graph")} for r in items]))
    save(name,__file__,arrays,dict(blocks=blocks,bill=bill,source=ft.sha(src),fork=ft.sha(original),
         free=ft.sha(suffix),models=[ft.sha(ft.SERVICE/f"models/genfp_shared_seed{s}.pt") for s in (0,1)],
         seconds=perf_counter()-tick))
    return name,bill


if __name__=="__main__":
    ft.INPUT,ft.SERVICE = map(Path,sys.argv[1:])
    jobs = sorted([j for j in ft.tasks(False) if j[0].startswith(("elec","micro"))],
                  key=lambda j:-j[1].stat().st_size)
    assert len(jobs)==16
    with ProcessPoolExecutor(8) as pool:
        for info in pool.map(extract,jobs):
            print(info,flush=True)

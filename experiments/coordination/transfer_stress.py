"""C4: live, read-only stress on the released U15 development transport inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import numpy as np
import torch

from equal_step import match, compare
from experiments.transfer.service_stress import (PUBLIC, MODELS, INTAKE, read, verified,
    run_method, replay, score, case, sha, extra_reference, write_csv)


def load_source(kind):
    intake = read(verified(PUBLIC/"intake.json", INTAKE))
    for name, pin in intake["models"].items():
        verified(MODELS/name, pin)
    return torch.load(verified(PUBLIC/(kind+".pt"),intake["public"][kind]),
                      map_location="cpu",weights_only=True)


def matched(ds, task, points):
    configs = match(ds.initial.numpy(), np.stack(points))
    details = {}
    utility, gaps = [], []
    ref = ds.observe(ds.initial, reference=False)
    for i, point in enumerate(configs):
        x = torch.from_numpy(point)
        ds.chart.require_feasible(x)
        obs = ds.observe(x, reference=False)
        cost, _, _ = task.score(obs, ref)
        obj = obs.equilibrium.service
        state = obs.equilibrium.state
        actual = state.q.abs() if obj.edge else state.p
        deficit = (obj.direction*(obj.limit-actual)).clamp_min(0).masked_fill(~obj.mask,0.)
        utility.append(-cost.numpy())
        gaps.append(deficit.numpy())
        details["cost"+str(i)] = cost.item()
        details["worst"+str(i)] = deficit.max().item()
    tol = float(obj.tolerance)
    details["type"] = str(compare(np.stack(utility),np.stack(gaps),tol)[0])
    details["l1"] = abs(configs[0]-ds.initial.numpy()).sum()
    return details, dict(matched=configs, gaps=np.stack(gaps), utilities=np.stack(utility))


@torch.no_grad()
def one(item):
    kind, name, scale, output = item
    torch.set_num_threads(1)
    sample = load_source(kind)[name]
    if kind=="water":
        sample["inputs"]["batch"]["demands"] *= scale
    ds, task = case(kind,"static",sample)
    extra = extra_reference(kind,ds)
    meta = dict(case=name, graph=name, kind=kind, label=str(scale))
    rows, bills, store, actions = [], [], {}, []
    if scale==1:
        old = PUBLIC.parent/(kind+"_stress")
        pins = read(old/"complete.json")["files"]
        raw = np.load(verified(old/(name+".npz"),pins[name+".npz"]))
    for method in ("shared0","shared1","MD","BT"):
        x, take, j, bill = run_method(ds,task,method,extra)
        hist = replay(ds,task,x,take,j)
        if scale==1:
            for key in ("cost","gap","count","ok","accepted","x"):
                q = x.numpy() if key=="x" else hist[key]
                np.testing.assert_allclose(q,raw["static/"+method+"/"+key],rtol=1e-8,atol=1e-8)
        if method.startswith("shared"):
            actions.append(x[1].numpy())
        rows.extend(score([meta],method,hist,extra))
        bills.append(dict(**meta,method=method,**bill))
        for key,value in dict(hist,x=x.numpy()).items():
            store[method+"/"+key] = value
    if scale==1:
        raw.close()
    pair, equal = matched(ds,task,actions)
    target = output/f"{name}_{scale:.1f}.npz"
    np.savez_compressed(target,**store,**equal)
    print(name,scale,pair["type"],flush=True)
    return rows,bills,dict(**meta,**pair),target.name,sha(target)


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    tasks = [(kind,name,w,out) for kind in ("micro","water") for name in load_source(kind)
             for w in ((.9,1.,1.1) if kind=="water" else (1.,))]
    assert len(tasks)==16
    rows,bills,pairs,pins = [],[],[],{}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for sub, costs, pair, filename, pin in pool.map(one,tasks):
            rows.extend(sub)
            bills.extend(costs)
            pairs.append(pair)
            pins[filename] = pin
    assert len(rows)==16*4*7*2
    for name, data in (("transport",rows),("bills",bills),("pairs",pairs)):
        path = out/(name+".csv")
        write_csv(path,data)
        pins[path.name] = sha(path)
    (out/"done.json").write_text(json.dumps(dict(inputs=INTAKE,files=pins,
        script=sha(Path(__file__)),equal_step=sha(Path(__file__).with_name("equal_step.py")),
        jobs=len(tasks),original_replays=6),indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)

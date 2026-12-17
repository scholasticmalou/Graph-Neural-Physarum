"""Compare a four-way volume schedule with the original path at equal cumulative L1."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

import fork_transport as ft


def locate(plan, target):
    lengths = (plan[1:]-plan[:-1]).abs().sum(2)
    length = torch.cat((lengths.new_zeros(1, lengths.size(1)),lengths.cumsum(0)))
    valid = length[-1] >= target-1.e-10
    crossed = (length<target[None]).sum(0).clamp(1,len(plan)-1)
    idx = torch.arange(len(target))
    last, nxt = plan[crossed-1,idx],plan[crossed,idx]
    before = length[crossed-1,idx]
    ratio = ((target-before)/lengths[crossed-1,idx].clamp_min(1.e-15)).clamp(0.,1.)
    point = (1-ratio[:,None])*last+ratio[:,None]*nxt
    actual = before+(point-last).abs().sum(1)
    assert (actual[valid]-target[valid]).abs().max()<1.e-9 if valid.any() else True
    return point, length[-1], actual, crossed, valid


@torch.no_grad()
def main():
    ft.INPUT,ft.SERVICE = map(Path,sys.argv[1:])
    torch.set_num_threads(1)
    data, hashes = [],{}
    for job in ft.tasks(False):
        name = job[0]
        path = ft.OUT/"four"/(name+".npz")
        if not path.exists():
            continue
        assert ft.sha(path)==json.loads(path.with_suffix(".json").read_bytes())["sha"]
        hashes[name] = ft.sha(path)
        with np.load(path) as packed:
            for block,ds,task,sample,items in ft.streams(job):
                obs0 = ds.observe(ds.initial, reference=False)
                compared = packed[block+"/state"]
                length = torch.from_numpy(packed[block+"/volume"][0].sum(1))
                for s in (0,1):
                    truth = sample["truth"][s]
                    p, full, spent, at, valid = locate(truth["x"],length)
                    ds.chart.require_feasible(p)
                    obs = ds.observe(p,reference=False)
                    cost, margin, success = task.score(obs,obs0)
                    for i,item in enumerate(items):
                        data.append(dict(task=item["task"],case=item["case"],graph=item["graph"],seed=s,
                            initial=float(truth["j"][0,i]),full_cost=float(truth["j"][-1,i]),
                            full_ok=int(truth["ok"][-1,i]),full_volume=float(full[i]),target=float(length[i]),
                            comparable=int(valid[i]),spent=float(spent[i]),at=int(at[i]),
                            stop_cost=float(cost[i]),stop_ok=int(margin[i]>=0),stop_success=int(success[i]),
                            four_cost=float(compared[3*s,i,-1,0]),four_ok=int(compared[3*s,i,-1,1])))
    assert len(data)==656
    (ft.OUT/"distance.json").write_text(json.dumps(dict(rows=data,hashes=hashes,
        source=ft.sha(Path(__file__))),allow_nan=False))
    print(len(data))


if __name__=="__main__":
    main()

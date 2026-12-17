"""Diagnose cost at a completed checkpoint without touching the training run."""
import json
import sys
from pathlib import Path
from time import perf_counter
import torch
from experiments.baselines import fsnet_water as fw
from experiments.baselines.matrix_fit import (
    ROOT, init, batches, sha, train_data, fs_batch, load_author_solver, AUTHOR, save,
)


def trace(seed):
    last = ROOT/"fit"/f"fs_micro{seed}"/"last.pt"
    state = torch.load(last,map_location="cpu",weights_only=True)
    e = len(state["history"])
    net,dual,opts = init("fs",seed)
    net.load_state_dict(state["net"])
    opts[0].load_state_dict(state["opts"][0])
    data = train_data("micro")
    author = load_author_solver(AUTHOR)
    calls = []
    original = fw._decimal_row
    rows = []
    start = perf_counter()

    def measure(z,lo,hi):
        tick = perf_counter()
        x = original(z,lo,hi)
        calls.append((perf_counter()-tick,max(map(abs,z))))
        if len(calls)%128==0:
            print("decimal",i,len(calls),round(sum(t for t,v in calls),3),max(v for t,v in calls),flush=True)
        return x

    fw._decimal_row = measure
    torch.manual_seed(261600+100*seed+e)
    for i,(ds,task) in enumerate(batches("fs_micro",data,e,seed)):
        calls.clear()
        tick = perf_counter()
        info = fs_batch(ds,task,net,opts[0],author)
        row = dict(epoch=e+1,batch=i,seconds=perf_counter()-tick,fallback_rows=len(calls),
                   fallback_seconds=sum(t for t,v in calls),max_logit=max([v for t,v in calls] or [0]),**info)
        rows.append(row)
        print(json.dumps(row),flush=True)
        if perf_counter()-start>45:
            break
    save(ROOT/f"replay{seed}.json",dict(code=sha(Path(__file__)),rows=rows))


if __name__=="__main__":
    torch.set_num_threads(1)
    trace(int(sys.argv[1]))

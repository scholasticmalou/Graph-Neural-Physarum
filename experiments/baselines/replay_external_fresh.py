"""Fresh water panels: load hydraulic objects inside independent processes, never fork them."""
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing as mp
from pathlib import Path
import sys

import torch

import replay_external_weights as replay


def shard(job):
    group,i,workers=job
    torch.set_num_threads(1)
    if group==0:
        from experiments.baselines import eval_external as mod
        rows=mod.prep("water","fresh")
        offset={v["case"]:j for j,v in enumerate(rows,20000)}
        cell,prefix,root="water","water_fresh/run",Path("assess")
    else:
        from experiments.baselines import matrix_eval as mod
        mod.inputs("water","fresh")
        cell,prefix,root="pdl_water","pdl_water/fresh",mod.ROOT/"assessment"
        offset={}
    replay.module=mod
    audit=json.loads((replay.SOURCE/"audit.json").read_bytes())
    assert replay.sha(replay.SOURCE/"training_audit.csv")==audit["files"]["training_audit.csv"]
    with (replay.SOURCE/"training_audit.csv").open() as f:
        weights=[r["weights"] for r in csv.DictReader(f) if r["run"]==cell]
    jobs=[]
    for key,sig in audit["batches"].items():
        name=key.split("/assessment/")[-1].split("/assess/")[-1]
        if name.startswith(prefix):
            jobs.append((cell,"fresh",str(root/name),offset,weights,sig))
    return sum(replay.run(j) for j in jobs[i::workers])


if __name__=="__main__":
    group=int(sys.argv[1])
    assert group in (0,3) and __debug__
    workers=4
    with ProcessPoolExecutor(workers,mp_context=mp.get_context("spawn")) as pool:
        n=sum(pool.map(shard,[(group,i,workers) for i in range(workers)]))
    assert n==256
    print("fresh water verified",group,n)

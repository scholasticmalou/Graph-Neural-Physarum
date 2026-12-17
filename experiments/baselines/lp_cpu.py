"""Parallel CPU launcher for the larger sparse GCN pass on a shared, GPU-busy host."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import torch

from experiments.baselines import lp_train as train
from experiments.baselines.lp_panels import OUT, CONFIG, TASKS, digest, check_sources


def worker(job):
    original=train.bootstrap
    def seed_cpu(seed):
        original(seed)
        torch.set_num_threads(4)
    train.bootstrap=seed_cpu
    try:
        return train.fit(job)
    finally:
        train.bootstrap=original


if __name__=="__main__":
    check_sources()
    spec=dict(launcher=digest(Path(__file__)),stamp=train.stamp(),workers=4,threads=4)
    (OUT/"cpu.json").write_text(json.dumps(spec,indent=2))
    jobs=[(task,"gcn",seed,"cpu") for task in TASKS for seed in CONFIG["seeds"]]
    with ProcessPoolExecutor(4) as pool:
        print(list(pool.map(worker,jobs)))

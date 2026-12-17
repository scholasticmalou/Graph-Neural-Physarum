"""Queue the eight C3 replicates across idle lab GPUs with restartable epoch logs."""
import os
from pathlib import Path
import subprocess
import sys

from .policy_c3 import ARMS


def main(devices):
    tasks = [f"{arm}_{seed}" for seed in (0, 1) for arm in ARMS
             if not (Path("runs")/f"{arm}_{seed}"/"history.json").exists()]
    assert devices and len(devices) == len(set(devices))
    free = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free",
                                    "--format=csv,noheader,nounits"], text=True)
    available = {row.split(",")[0] for row in free.splitlines() if int(row.split(",")[1]) >= 23000}
    assert set(devices) <= available, available
    for i, device in enumerate(devices):
        queue = tasks[i::len(devices)]
        if not queue:
            continue
        with open(f"train_{device}.log", "ab") as log:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, OMP_NUM_THREADS="1")
            cmd = [sys.executable, "-B", "-u", "-m", "experiments.coordination.train_c3", *queue]
            proc = subprocess.Popen(cmd, env=env, start_new_session=True,
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        print(device, proc.pid, queue)


if __name__ == "__main__":
    main(sys.argv[1:])

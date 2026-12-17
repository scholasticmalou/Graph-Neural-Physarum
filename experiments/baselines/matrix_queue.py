"""U18 approved scope. Independent, restartable one-CPU workers."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from experiments.baselines.matrix_fit import ROOT, CELLS, pin, read, save

APPROVED = ("fs_micro","pdl_function","pdl_water","pdl_micro","pdl_heat")


def start(job):
    cell,seed,phase = job
    assert cell in APPROVED
    if phase=="fit":
        call = ["matrix_fit",cell,"--seed",str(seed)]
        done = ROOT/"fit"/(cell+str(seed))/"complete.json"
    else:
        call = ["matrix_eval",cell]
        done = ROOT/"assessment"/cell/"complete.json"
    if done.exists():
        assert read(done)["pin"]==pin()
        return 0
    logfile = ROOT/f"{phase}_{cell}{seed}.log"
    cmd = [sys.executable,"-B","-u","-m","experiments.baselines."+call[0],*call[1:]]
    with logfile.open("a",encoding="utf8") as log:
        print(json.dumps(cmd),file=log,flush=True)
        child = subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=False)
    print(job,child.returncode,flush=True)
    return child.returncode or int(not done.exists())


if __name__=="__main__":
    phase = sys.argv[1]
    assert __debug__ and phase in ("fit","evaluate")
    cells = tuple(sys.argv[2:] or APPROVED)
    assert len(set(cells))==len(cells) and set(cells).issubset(APPROVED)
    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    freeze = pin()
    assert all(read(ROOT/"gate"/(c+".json"))["pin"]==freeze for c in cells)
    jobs = [(c,s,phase) for c in cells for s in ((0,1) if phase=="fit" else ("",))]
    lock = ROOT/(phase+"_plan.json")
    plan = dict(pin=freeze,jobs=[list(j) for j in jobs])
    if lock.exists():
        assert read(lock)==plan
    else:
        save(lock,plan)
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        codes = list(pool.map(start,jobs))
    if any(codes):
        raise RuntimeError([j for j,c in zip(jobs,codes) if c])

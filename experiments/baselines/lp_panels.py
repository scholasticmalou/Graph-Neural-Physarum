"""Prepare independent supervised data for the fixed C4-B LP panel."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import scipy
import torch

from experiments.baselines.lp_admission import ROOT as PREVIOUS, digest, upstream, optimum, violation

OUT = Path("archive/genfp_lp_external_20261217")
LOCK = Path("experiments/protocols/GENFP_LP_EXTERNAL_2026-12-17.json")
CONFIG = json.loads(LOCK.read_text())
EVAL = PREVIOUS/"lp_solutions.npz"
TASKS = ("packing","covering")


def check_sources():
    assert digest(EVAL)==CONFIG["evalHash"]
    for filename,expected in CONFIG["files"].items():
        assert digest(Path(filename))==expected,filename


def fingerprint(a):
    return sha256(a.tobytes()).hexdigest()


def chunk(i):
    torch.set_num_threads(1)
    generate=upstream("helper.py","gen_gen_lp")
    task=TASKS[i//6]
    fold=i%6
    n=CONFIG["train"]//5 if fold<5 else CONFIG["valid"]
    np.random.seed(CONFIG["dataSeed"]+i)
    mats=np.zeros((n,70,70))
    size=np.zeros((n,2),dtype=int)
    target=np.zeros((n,70))
    ids=[]
    for j in range(n):
        r,c=np.random.randint(50,71,2)
        a=generate(c,r,.6).numpy()
        sol=optimum(a,task=="packing")
        assert violation(a,sol,task=="packing")<=1e-7 and sol.sum()>0
        mats[j,:r,:c],target[j,:c],size[j]=a,sol,(r,c)
        ids.append(fingerprint(a))
    path=Path("panels")/f"{task}_{fold}.npz"
    np.savez(path,a=mats,x=target,size=size,ids=ids)
    return str(path),digest(path),ids


def dataset(task,split):
    if split=="eval":
        with np.load(EVAL) as file:
            return [(file[f"{task}/{i:03d}/A"],file[f"{task}/{i:03d}/x"]) for i in range(100)]
    manifest=json.loads((OUT/"inputs.json").read_text())
    assert manifest["config"]==digest(LOCK)
    result=[]
    for index in (range(5) if split=="train" else [5]):
        filename=f"panels/{task}_{index}.npz"
        assert digest(Path(filename))==manifest["files"][filename]
        with np.load(filename) as f:
            a,x=f["a"],f["x"]
            result.extend((a[i,:m,:n],x[i,:n]) for i,(m,n) in enumerate(f["size"]))
    assert len(result)==CONFIG[split]
    return result


if __name__=="__main__":
    check_sources()
    OUT.mkdir(parents=True,exist_ok=True)
    Path("panels").mkdir(exist_ok=True)
    ids={fingerprint(a) for t in TASKS for a,_ in dataset(t,"eval")}
    assert len(ids)==200
    files={}
    with ProcessPoolExecutor(6) as pool:
        for f,pin,keys in pool.map(chunk,range(12)):
            assert len(set(keys))==len(keys) and not ids.intersection(keys)
            ids.update(keys)
            files[f]=pin
            print(f,len(ids),flush=True)
    assert len(ids)==10400
    (OUT/"inputs.json").write_text(json.dumps(dict(files=files,unique=len(ids),script=digest(__file__),
        config=digest(LOCK),scipy=scipy.__version__,numpy=np.__version__,torch=torch.__version__,
        admission=digest(Path(__file__).with_name("lp_admission.py"))),indent=2))

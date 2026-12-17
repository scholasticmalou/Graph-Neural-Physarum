"""Read-only replay of the exact U16/17/18 external weights inside each pinned runtime."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

BASE=Path(__file__).resolve().parents[2]
OUT=BASE/"archive/genfp_external_release_20261217"
SOURCE=BASE/"archive/genfp_external_matrix_20261217"
CELLS=(("micro","water"),("power","function","heat"),("fs_micro",),
       ("pdl_micro","pdl_water","pdl_heat","pdl_function"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(job):
    cell,phase,source,offset,weights,signature=job
    t0=perf_counter()
    src=Path(source)
    pin=json.loads(src.read_bytes())
    assert sha(src)==signature and sha(src.with_suffix(".npz"))==pin["sha"]
    stamp=dict(source=signature,script=sha(__file__),weights=weights)
    dest=OUT/"replay"/cell/phase/(src.stem+".json")
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        old=json.loads(dest.read_bytes())
        assert old["stamp"]==stamp
        return old["n"]
    lock=pin.get("lock",pin.get("pin"))
    orig=lock["weights"]
    assert weights==([orig[str(i)] for i in (0,1)] if isinstance(orig,dict) else orig)
    counts=dict(n=0,points=0,nonidentical=0)
    errors={}
    with np.load(src.with_suffix(".npz")) as raw:
        for item in pin.get("results",pin.get("rows")):
            r=item["row"]
            key=r["case"]
            if cell in CELLS[0]:
                name=item["method"]
                if not name.startswith(("FSNet","CDU")):
                    continue
                seed=int(name[-1])
                ds,task=module.EXTRA[key] if phase=="fresh" else module.load_sample(module.PUBLIC,r)
                x,accepted,bill=module.external(cell,ds,task,seed,offset[key])
            else:
                seed=item["seed"]
                name=str(seed)
                ds,task=module.EXTRA[key] if phase=="fresh" else module.load_sample(module.PUBLIC,r)
                model=module.model(cell,seed)
                if cell in CELLS[1]:
                    x,accepted,bill=module.dispatch(ds,task,model)
                else:
                    x,accepted,bill=module.predict(model,cell.split("_")[0],ds,task,seed,key)
            assert bill["loaded"]==len(x)==item["bill"]["loaded"]
            assert bill["gradient"]==item["bill"]["gradient"]
            data=module.score(ds,task,x,accepted)
            counts["n"]+=1
            counts["points"]+=len(x)
            identical=True
            for field in ("x","accepted","cost","ok","win","gap","count"):
                expected=raw[f"{key}/{name}/{field}"]
                now=data[field]
                assert now.shape==expected.shape and now.dtype==expected.dtype,(source,key,field)
                if field in ("x","cost","gap"):
                    assert np.isfinite(now).all()
                    errors[field]=max(errors.get(field,0.),float(abs(now-expected).max()))
                    np.testing.assert_allclose(now,expected,rtol=1e-9,atol=1e-10,err_msg=str((source,key,field)))
                else:
                    np.testing.assert_array_equal(now,expected)
                identical &= now.tobytes()==expected.tobytes()
            counts["nonidentical"]+=int(not identical)
    assert counts["n"]>0
    result=dict(stamp=stamp,**counts,errors=errors,seconds=perf_counter()-t0)
    dest.with_suffix(".next").write_text(json.dumps(result))
    dest.with_suffix(".next").replace(dest)
    return counts["n"]


def main(group,workers):
    global module
    torch.set_num_threads(1)
    if group==0:
        from experiments.baselines import eval_external as module
    elif group==1:
        from experiments.baselines import transfer_eval as module
        module.select()
        module.PUBLIC=torch.load(module.TASKS/"public/tasks.pt",map_location="cpu",weights_only=True)
    else:
        from experiments.baselines import matrix_eval as module
    audit=json.loads((SOURCE/"audit.json").read_bytes())
    batch_hashes={k.split("/assessment/")[-1].split("/assess/")[-1]:v for k,v in audit["batches"].items()}
    assert sha(SOURCE/"training_audit.csv")==audit["files"]["training_audit.csv"]
    with (SOURCE/"training_audit.csv").open() as f:
        training=list(csv.DictReader(f))
    for cell in CELLS[group]:
        weights=[r["weights"] for r in training if r["run"]==cell]
        assert len(weights)==2
        for phase in (("public","fresh") if cell in ("water","pdl_water") else ("public",)):
            offsets={}
            if group==0:
                lst=module.prep(cell,phase)
                offsets={v["case"]:k for k,v in enumerate(lst,10000 if phase=="public" else 20000)}
                prefix=f"{cell}_{phase}/run"
                root=Path("assess")
            elif group==1:
                prefix=f"{cell}_{phase}/batch"
                root=Path("assessment")
            else:
                module.inputs(cell.split("_")[1],phase)
                prefix=cell+"/"+phase
                root=module.ROOT/"assessment"
            jobs=[(cell,phase,str(root/f),offsets,weights,sig) for f,sig in batch_hashes.items() if f.startswith(prefix)]
            assert jobs
            with ProcessPoolExecutor(workers,mp_context=mp.get_context("fork")) as pool:
                n=sum(pool.map(run,jobs))
            print(cell,phase,n,flush=True)


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument("group",type=int,choices=range(4))
    p.add_argument("--workers",type=int,default=4)
    main(**vars(p.parse_args()))

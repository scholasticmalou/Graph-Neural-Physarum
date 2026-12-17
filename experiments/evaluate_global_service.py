"""Replay a locked Pair, verify the old control, and score a matched Global Service."""
import json
from pathlib import Path
import sys

import torch

from train_global_service import ARMS, model, u
import evaluate_condition as ev
from audit_condition_release import branch

a,e=u.a,u.e


def load_models():
    models=ev.old.controls()
    for s in (0,1):
        for arm in ARMS:
            root=Path(f"out/{arm}{s}")
            assert e.read(root/"manifest.json")["weights"]==e.digest(root/"e12.pt")
            models[arm+str(s)]=model(arm,s,12)
    return models


def lock():
    controls=e.read(Path("paired/locked.json"))["weights"]
    fingerprints=e.fingerprint(load_models())
    for k,v in fingerprints.items():
        if not k.startswith("global"):
            assert v==controls[k],k
    for s in (0,1):
        ref=e.read(Path(f"paired/out/pair{s}/history.json"))
        for arm in ARMS:
            root=Path(f"out/{arm}{s}")
            meta=e.read(root/"manifest.json")
            assert meta["source"]==e.digest(Path(f"prior/out/margin{s}/manifest.json"))
            assert meta["history"]==e.digest(root/"history.json")
            assert meta["initial"]==controls["margin"+str(s)]
            assert meta["arm"]==arm and meta["seed"]==s
            assert all(e.digest(Path(k))==d for k,d in meta["refs"].items())
            init=torch.load(root/"e0.pt",weights_only=True)
            assert a.sha256_tensors({k:v for k,v in init.items() if not k.startswith("global_service.")})==meta["initial"]
            assert len(ref)==12
            for row,old in zip(e.read(root/"history.json"),ref,strict=True):
                assert row["task"]==old["task"] and row["epoch"]==old["epoch"]
                assert len(row["updates"])==16
                for x,y in zip(row["updates"],old["updates"],strict=True):
                    assert all(x[k]==y[k] for k in ("strict","loose","normal","head"))
                    if arm=="pair":
                        assert x==y
                    else:
                        assert torch.tensor(x["ratio"]).shape==(15,8)
    with Path("locked.json").open("x") as f:
        json.dump(dict(weights=fingerprints,protocol=e.digest(Path("experiments/GENFP_GLOBAL_SERVICE_2026-12-12.md"))),f)
    print("Paired updates, weights and original E12 Pair verified")


@torch.no_grad()
def run(indices):
    hashes=e.read(Path("locked.json"))["weights"]
    models=load_models()
    assert e.fingerprint(models)==hashes
    files=e.read(Path("paired/GENFP_CONDITION_2026-12-12.json"))["files"]
    for i in indices:
        src=Path(f"paired/eval/{i}.json")
        assert files[str(i)]==e.digest(src)
        old=e.read(src)
        split,h,j=e.JOBS[i%20]
        folder=Path(ev.PANELS[i//20])
        assert (old["split"],old["head"],old["j"])==(split,h,j)
        assert old["seal"]==e.digest(folder/"seal.json")
        cases=e.inputs(split,h,j,True,folder=folder)
        detailed=60<=i<70
        outputs={k:{} for k in old["outputs"]}
        released={}
        for name,m in models.items():
            if not name.startswith("global"):
                assert old["hashes"][name]==hashes[name]
            if name[:-1] not in ARMS:
                for task in outputs:
                    outputs[task][name]=old["outputs"][task][name]
                continue
            scored=ev.assess(m,cases,detailed)
            for task,rows in scored.items():
                if name.startswith("pair"):
                    assert rows==old["outputs"][task][name],(i,task,name)
                outputs[task][name]=rows
            if detailed:
                released[name]={task:branch(m,b,scored[task]) for task,b in cases.items()}
        assert e.fingerprint(models)==hashes
        dest=Path(f"eval/{i}.json")
        dest.write_text(json.dumps(dict(shard=i,split=split,head=h,j=j,seal=old["seal"],hashes=hashes,
                                        outputs=outputs),allow_nan=False))
        if detailed:
            Path(f"release/{i}.json").write_text(json.dumps(dict(rows=released,source=e.digest(dest)),allow_nan=False))
        print(dest,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    a.enable_strict_determinism(0)
    if sys.argv[1]=="lock":
        lock()
    else:
        run(list(map(int,sys.argv[1:])))

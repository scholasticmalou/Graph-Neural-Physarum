"""Compare a real saved CDU update against both optimized paths, without committing weights."""
import argparse
from contextlib import nullcontext
import gc
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
from cdu_accel import accelerated,p,strict

OUT=strict.OUT
FAST=OUT/"speed"
PIN=FAST/"before.pt"


def build(state):
    args=argparse.Namespace(**strict.info(OUT/strict.info(OUT/"status.json")["result"]/"args.json"))
    args.use_wandb=False
    pair=(p.PrimalModel(args,strict.DEVICE,unrolled=True),p.DualModel(args,strict.DEVICE))
    opts={n:torch.optim.Adam(net.parameters(),lr=lr) for n,net,lr in
          zip(("primal","dual"),pair,(args.lr_main,args.lr_dual_main),strict=True)}
    trainer=p.Trainer(*pair,opts,strict.DEVICE,args)
    strict.restore(trainer,state)
    return trainer


def flatten(items):
    return torch.cat([x.detach().float().reshape(-1).cpu() for x in items])


def run(path,mode,data,steps):
    gc.collect()
    torch.cuda.empty_cache()
    state=torch.load(PIN,weights_only=False)
    trainer=build(state)
    net=getattr(trainer,mode+"_model")
    opt=getattr(trainer,mode+"_optimizer")
    mult=state["multipliers"][mode]
    bs=1 if mode=="primal" else 256
    records=[]
    torch.autograd.set_detect_anomaly(True)
    with (accelerated(path) if path else nullcontext()):
        track=[]
        original=p.DualModel.DA
        def record(*args,**kwargs):
            out=original(*args,**kwargs)
            track.append(torch.stack(out[0]).detach().cpu())
            return out
        with patch.object(p.DualModel,"DA",record):
            for j in range(steps):
                loader=p.DataLoader(p.WirelessDataset(data[j*bs:(j+1)*bs]),batch_size=bs,shuffle=False)
                torch.cuda.synchronize()
                t0=time.perf_counter()
                loss,mult=trainer.train(0,loader,mult,mode=mode)
                torch.cuda.synchronize()
                elapsed=time.perf_counter()-t0
                result=dict(loss=torch.tensor([float(loss)],dtype=torch.double),seconds=elapsed,
                            params=flatten([*trainer.primal_model.state_dict().values(),
                                            *trainer.dual_model.state_dict().values()]),
                            grads=flatten([t.grad for t in net.parameters() if t.grad is not None]),
                            adam=flatten([t for v in opt.state.values() for t in v.values() if torch.is_tensor(t)]),
                            multiplier=mult.detach().cpu(),cpu_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state())
                if mode=="primal":
                    result["da"]=track.pop()
                    assert result["da"].shape==(50,1000)
                records.append(result)
                print(path or "author",mode,j,round(elapsed,4),loss,flush=True)
    return records


def compare(records,base):
    errors={}
    good=True
    for x,y in zip(records,base,strict=True):
        for key in y:
            if key=="seconds":
                continue
            a,b=x[key],y[key]
            assert a.shape==b.shape and torch.isfinite(a).all()
            top=float((a.double()-b.double()).abs().max())
            rel=float(torch.linalg.vector_norm(a.double()-b.double())/
                      torch.linalg.vector_norm(b.double()).clamp_min(1.e-30))
            entry=errors.setdefault(key,dict(absolute=0.,relative=0.))
            entry["absolute"]=max(entry["absolute"],top)
            entry["relative"]=max(entry["relative"],rel)
            if key.endswith("rng"):
                good &= torch.equal(a,b)
            elif key=="loss":
                good &= (top<=1e-5 or rel<=1e-6)
            else:
                good &= rel<=1e-5
    return dict(passed=bool(good),errors=errors,seconds=[t["seconds"] for t in records])


def main():
    assert __debug__ and torch.cuda.device_count()==1
    deterministic=os.getenv("CDU_REPRODUCIBLE")=="1"
    torch.use_deterministic_algorithms(deterministic)
    torch.set_num_threads(1)
    p.wandb.log=lambda *args,**kwargs:None
    FAST.mkdir(exist_ok=True)
    if not PIN.exists():
        os.link(strict.CHECK,PIN)
    strict.STAMP=strict.checked_inputs()
    assert strict.info(OUT/"gate.json")["stamp"]==strict.STAMP
    data=torch.load(OUT/"data.json",weights_only=False,map_location="cpu")["train"]
    assert all(torch.equal(v.transmitters_index,torch.arange(100)) for v in data)
    log=dict(checkpoint=p.sha(PIN),cycle=torch.load(PIN,weights_only=False,map_location="cpu")["next_cycle"],
             script=p.sha(__file__),core=p.sha(Path(__file__).with_name("cdu_accel.py")),
             stamp=strict.STAMP,gpu=os.environ["CUDA_VISIBLE_DEVICES"],deterministic=deterministic)
    for mode,steps in (("primal",3),("dual",2)):
        result={}
        base=run(None,mode,data,steps)
        result["author"]=compare(base,base)
        for path in ("eager","graph") if mode=="primal" else ("eager",):
            try:
                result[path]=compare(run(path,mode,data,steps),base)
            except Exception as e:
                import traceback
                traceback.print_exc()
                result[path]=dict(passed=False,error=repr(e))
            print(path,mode,result[path],flush=True)
        if any(any(t["absolute"]>0 for t in v.get("errors",{}).values()) for v in result.values()):
            result["repeat"]=compare(run(None,mode,data,steps),base)
        log[mode]=result
        strict.atomic(FAST/("ordered.json" if deterministic else "ordered_default.json"),log)


if __name__=="__main__":
    main()

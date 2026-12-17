"""Bounded two-seed LP training; the C4-B development panel is scored separately."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from experiments.baselines.lp_panels import OUT,CONFIG,LOCK,TASKS,check_sources,dataset,digest
from experiments.baselines.lp_models import MODELS,FastGD,build,gd_reference,infer,pack,raw_gd


def stamp():
    return {p.name:digest(p) for p in (Path(__file__),Path(__file__).with_name("lp_models.py"),
                                        LOCK,OUT/"inputs.json")}


def bootstrap(seed):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    np.random.seed(seed)
    # Disable incompatible optional pandas accelerators on the lab machine.
    for name in ("numexpr","bottleneck"):
        sys.modules[name]=None


def batches(size,epoch,seed):
    order=np.random.default_rng([CONFIG["dataSeed"],seed,epoch]).permutation(size)
    return [order[i:i+CONFIG["batch"]] for i in range(0,size,CONFIG["batch"])]


def mse(est,batch):
    return (((est-batch[3]).square()*batch[2]).sum(1)/batch[2].sum(1)).mean()


def validate(task,name,device):
    bootstrap(0)
    data=dataset(task,"train")[:CONFIG["batch"]]
    a,y=data[0]
    if name=="gd":
        base=gd_reference(task).double()
        model=FastGD(base,task=="packing")
    else:
        model=build(task,name).double()
    model.eval()
    x=torch.tensor(a,dtype=torch.float64,requires_grad=True)
    b=pack(data[:1],"cpu",torch.float64)
    estimate=infer(model,(x[None],*b[1:]))[0]
    grad=torch.autograd.grad(estimate.square().sum(),x)[0]
    assert torch.isfinite(grad).all() and grad.abs().max()>0
    log=dict(params=sum(p.numel() for p in model.parameters()),input_grad=grad.abs().max().item())
    if name=="gd":
        direct=raw_gd(base,x,task=="packing")
        ref=torch.autograd.grad(direct.square().sum(),x)[0]
        torch.testing.assert_close(estimate,direct,rtol=1e-8,atol=1e-9)
        torch.testing.assert_close(grad,ref,rtol=1e-7,atol=1e-9)
        log.update(forward=float((estimate-direct).detach().abs().max()),grad=float((grad-ref).abs().max()))
    else:
        changed=pack([(a*.8,y)],"cpu",torch.float64)
        with torch.no_grad():
            disconnected=(infer(model,b,"")-infer(model,changed,"")).abs().max().item()
            sensitivity=(infer(model,b)-infer(model,changed)).abs().max().item()
        log.update(blank_relation_change=disconnected,reconnected_change=sensitivity)
        assert disconnected==0. and sensitivity>1e-10
    with torch.no_grad():
        rng=np.random.default_rng(303)
        r,c=rng.permutation(len(a)),rng.permutation(len(y))
        shuffled=pack([(a[r][:,c],y[c])],"cpu",torch.float64)
        out=infer(model,shuffled)[0]
        torch.testing.assert_close(out,estimate[c],rtol=1e-8,atol=1e-9)
        together=infer(model,pack(data[:3],"cpu",torch.float64))[0,:len(y)]
        torch.testing.assert_close(together,estimate,rtol=1e-8,atol=1e-9)
    model=model.float().to(device).train()
    batch=pack(data,device)
    opt=torch.optim.Adam(model.parameters(),lr=CONFIG["lr"])
    before=[p.detach().clone() for p in model.parameters()]
    tick=perf_counter()
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss=mse(infer(model,batch),batch)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        opt.step()
    assert any(not torch.equal(z,p) for z,p in zip(before,model.parameters()))
    log["batch_s"]=(perf_counter()-tick)/2
    return log


def fit(job):
    task,name,seed,device=job
    bootstrap(seed)
    cfg=stamp()
    assert json.loads((OUT/"gate.json").read_text())["stamp"]==cfg
    train=dataset(task,"train")
    valid=dataset(task,"valid")
    label=f"{task}_{name}_{seed}"
    save=OUT/(label+".pt")
    report=OUT/(label+".json")
    if report.exists():
        meta=json.loads(report.read_text())
        assert meta["stamp"]==cfg and meta["weights"]==digest(save)
        return label,meta["best_epoch"]
    model=build(task,name).float().to(device)
    opt=torch.optim.Adam(model.parameters(),lr=CONFIG["lr"])
    start=perf_counter()
    best=np.inf
    hist=[]
    tmp=Path("panels")/(label+".resume")
    if tmp.exists():
        old=torch.load(tmp,map_location=device,weights_only=False)
        assert old["stamp"]==cfg
        model.load_state_dict(old["model"])
        opt.load_state_dict(old["optim"])
        hist,best,choice=old["history"],old["best"],old["choice"]
    for epoch in range(len(hist),CONFIG["epochs"]):
        model.train()
        losses=[]
        order=batches(len(train),epoch,seed)
        for ids in order:
            batch=pack([train[j] for j in ids],device)
            opt.zero_grad(set_to_none=True)
            loss=mse(infer(model,batch),batch)
            assert torch.isfinite(loss), (label,epoch)
            loss.backward()
            opt.step()
            losses.append(loss.item()*len(ids))
        model.eval()
        with torch.no_grad():
            v=[]
            for j in range(0,len(valid),CONFIG["batch"]):
                batch=pack(valid[j:j+CONFIG["batch"]],device)
                v.append(mse(infer(model,batch),batch).item()*len(batch[0]))
        val=sum(v)/len(valid)
        assert np.isfinite(val)
        if val<best:
            best=val
            choice=epoch+1
            torch.save(model.state_dict(),save)
        hist.append(dict(epoch=epoch+1,order=sha256(np.concatenate(order).tobytes()).hexdigest(),
                         train=sum(losses)/len(train),valid=val,updates=len(order)))
        print(label,epoch+1,hist[-1]["train"],val,round(perf_counter()-start,2),flush=True)
        torch.save(dict(stamp=cfg,model=model.state_dict(),optim=opt.state_dict(),history=hist,
                        best=best,choice=choice),tmp.with_suffix(".next"))
        tmp.with_suffix(".next").replace(tmp)
    record=dict(stamp=cfg,task=task,method=name,seed=seed,device=device,history=hist,
                params=sum(p.numel() for p in model.parameters()),seconds=perf_counter()-start,
                best_epoch=choice,weights=digest(save))
    report.write_text(json.dumps(record,indent=2))
    return label,choice


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("gate","fit"))
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--method",choices=MODELS)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    check_sources()
    if args.action=="gate":
        checks={}
        for name in MODELS:
            for task in TASKS:
                item=validate(task,name,args.device)
                checks[f"{task}_{name}"]=item
                print(task,name,item,flush=True)
        (OUT/"gate.json").write_text(json.dumps(dict(stamp=stamp(),checks=checks,device=args.device),indent=2))
    else:
        jobs=[(task,name,seed,args.device) for name in MODELS if args.method in (None,name)
              for task in TASKS for seed in CONFIG["seeds"]]
        if args.device=="cpu":
            with ProcessPoolExecutor(args.workers) as pool:
                print(list(pool.map(fit,jobs)))
        else:
            for job in jobs:
                print(fit(job))

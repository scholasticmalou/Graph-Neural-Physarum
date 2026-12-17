"""C3-E paired training and C3 common solver interface."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
import numpy as np

from .fit_refresh import init, fingerprints
from .policy_c3 import loss_parts
from .prepare_c3 import digest
from .refresh_policy import roll
from .score_refresh import evaluate, policies, load_networks, confirm_panel
from .train_c3 import EPOCHS, BATCH, dataset, DATA, initial_hash
from .value_credit import run, importance

WORK = Path("credit")
MODES = ("use_now_net","use_post_net")


def code():
    paths = [Path(__file__), Path(__file__).with_name("value_credit.py"),
             Path("experiments/protocols/GENFP_C3_CREDIT_2026-12-17.md")]
    return {**fingerprints(),**{p.name:digest(p) for p in paths}}


def checks(device):
    h, ids, p = dataset("train",device)
    net, order = init(0,len(ids),device)
    idx = order[0,:12]
    h, x = h[ids[idx]],p[idx]
    report = {}
    snr = torch.tensor([0.,1.e-6,.2,1.,400.],device=device,dtype=h.dtype)
    torch.testing.assert_close(importance(torch.log2(1+snr)),
                               torch.log2(1+snr)-torch.log2(1+snr/2))
    for arm in MODES:
        net.zero_grad(set_to_none=True)
        ref = roll(h,x,arm.replace("use","slack"),net)
        val = run(h,x,arm,net)
        assert torch.equal(val,ref)
        loss_parts(val).sum().backward()
        report[arm] = float(net.read[-1].weight.grad.norm())
        assert report[arm] > 0
    with torch.no_grad():
        net.read[-1].weight.normal_(0.,.04)
    for arm in MODES:
        torch.testing.assert_close(run(h,x,arm,net,uniform=True),
                                   roll(h,x,arm.replace("use","slack"),net))
        rates, power, _ = run(h,x,arm,net,trace=True)
        good = rates[:,:,:50]>=1.5-1e-8
        assert not (good[:,:-1]&~good[:,1:]).any()
        assert power.diff(dim=1).abs().sum(2).max() <= 10+1e-9
        perm = torch.cat([torch.randperm(50),50+torch.randperm(50)]).to(device)
        torch.testing.assert_close(run(h[:,perm][:,:,perm],x[:,perm],arm,net),
                                   rates[:,:,perm],rtol=1e-6,atol=1e-7)
        p0 = x.new_full((2,100),.61,requires_grad=True)
        v = torch.randn_like(p0)
        def fn(u):
            return run(h[:2],u,arm,net,steps=3)[:,-1].mean()
        exact = torch.autograd.grad(fn(p0),p0)[0]
        fd = (fn(p0+1e-7*v)-fn(p0-1e-7*v))/2e-7
        torch.testing.assert_close(fd, (exact*v).sum(), atol=1e-7,rtol=1e-4)
        report["fd_"+arm] = float((fd.detach()-(exact*v).sum()).abs())
    return report


def train(folder, task, runner, loss, stamp):
    root = folder/task
    root.mkdir(parents=True, exist_ok=True)
    arm, seed = task.rsplit("_",1)
    seed = int(seed)
    h,ids,p = dataset("train","cuda")
    hv,idv,pv = dataset("valid","cuda")
    model, order = init(seed,len(ids),"cuda")
    desc = dict(arm=arm,seed=seed,code=stamp,init=initial_hash(model),
                order=digest(order.cpu().numpy().tobytes()),device=os.getenv("CUDA_VISIBLE_DEVICES"))
    opt = torch.optim.Adam(model.parameters(),lr=.003)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS-1,eta_min=.0003)
    dest = root/"last.pt"
    rows = []
    if dest.exists():
        old = torch.load(dest,map_location="cuda",weights_only=True)
        assert stamp == old["config"]["code"]
        model.load_state_dict(old["model"])
        opt.load_state_dict(old["optimizer"])
        lr.load_state_dict(old["scheduler"])
        rows = old["rows"]
    for epoch in range(len(rows),EPOCHS):
        start = time.perf_counter()
        values = []
        model.train()
        for j in order[epoch].split(BATCH):
            opt.zero_grad(set_to_none=True)
            parts = loss(runner(h[ids[j]],p[j],arm,model))
            parts.sum().backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            values.append(torch.cat((parts.detach(),norm.reshape(1))))
            opt.step()
        model.eval()
        with torch.no_grad():
            valid = loss(runner(hv[idv],pv,arm,model))
        arr = torch.stack(values).cpu().numpy()
        assert np.isfinite(arr).all() and torch.isfinite(valid).all()
        row = dict(epoch=epoch+1,lr=opt.param_groups[0]["lr"],validation=valid.tolist(),
                   updates=len(arr),train=arr[:,:-1].mean(0).tolist(),
                   clipped=int((arr[:,-1]>1).sum()),grad_median=float(np.median(arr[:,-1])),
                   grad_max=float(arr[:,-1].max()),grad_first=float(arr[0,-1]),
                   seconds=time.perf_counter()-start)
        rows.append(row)
        if epoch < EPOCHS-1:
            lr.step()
        tmp = dest.with_suffix(".tmp")
        torch.save(dict(config=desc,rows=rows,model=model.state_dict(),optimizer=opt.state_dict(),
                        scheduler=lr.state_dict()),tmp)
        tmp.replace(dest)
        print(task,row,flush=True)
    (root/"history.json").write_text(json.dumps(dict(config=desc,rows=rows,sha=digest(dest)),indent=2))


def schedule(module, folder, modes, devices):
    info = subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free",
                                    "--format=csv,noheader,nounits"],text=True)
    free = {s.split(",")[0] for s in info.splitlines() if int(s.split(",")[1])>=23000}
    assert devices and set(devices)<=free and len(set(devices))==len(devices),free
    jobs = [f"{m}_{s}" for s in (0,1) for m in modes
            if not (folder/f"{m}_{s}"/"history.json").exists()]
    for i,dev in enumerate(devices):
        tasks = jobs[i::len(devices)]
        if not tasks:
            continue
        with (folder/f"worker_{dev}.log").open("ab") as f:
            child = subprocess.Popen([sys.executable,"-B","-u","-m",module,"train",*tasks],
                start_new_session=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=dev),
                stdin=subprocess.DEVNULL,stdout=f,stderr=f)
        print(dev,child.pid,tasks)


def methods():
    runs = policies()
    for (arm,seed),net in load_networks(WORK,MODES,code(),"cuda").items():
        for variant, opts in (("",{}),("_swap",dict(swap=True)),("_flat",dict(uniform=True))):
            runs[arm+variant,seed] = partial(run, mode=arm,net=net,trace=True,**opts)
    for name in ("use_now_load","use_now_price","use_post_price"):
        runs[name,-1] = partial(run,mode=name,trace=True)
    return runs


if __name__ == "__main__":
    torch.set_num_threads(1)
    cli = argparse.ArgumentParser()
    cli.add_argument("command",choices=("gate","launch","train","valid","test","confirm"))
    cli.add_argument("jobs",nargs="*")
    args = cli.parse_args()
    cmd = args.command
    if cmd == "gate":
        WORK.mkdir(exist_ok=True)
        info = {dev:checks(dev) for dev in ("cpu","cuda")}
        print(info)
        (WORK/"gate.json").write_text(json.dumps(dict(**info,code=code()),indent=2))
    elif cmd in ("launch","train"):
        assert json.loads((WORK/"gate.json").read_text())["code"] == code()
        if cmd == "launch":
            schedule(__spec__.name, WORK, MODES,args.jobs)
        else:
            for job in args.jobs:
                train(WORK,job,run,loss_parts,code())
    else:
        path = confirm_panel() if cmd=="confirm" else DATA/(cmd+".npz")
        evaluate(path, WORK/cmd,methods(),list(MODES)+["slack_now_net","slack_post_net"],cmd!="valid")

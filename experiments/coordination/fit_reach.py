"""Run the C3-D validation and paired continuation without changing C3-E."""
import argparse
from functools import partial
import json
from pathlib import Path

import torch
import numpy as np

from .c3_gate_report import requirements
from .fit_credit import code as e_code, train, schedule, MODES, WORK
from .fit_refresh import init
from .policy_c3 import loss_parts, C, mv, TARGET, trajectory
from .prepare_c3 import DATA, digest
from .reachable import run, inputs
from .refresh_policy import Refresh
from .report_c3 import save
from .score_refresh import evaluate, load_networks, models
from .train_c3 import dataset
from .value_credit import run as original

OUT = Path("reach")
D1 = ("help",)


def stamp():
    files = [Path(__file__), Path(__file__).with_name("reachable.py"),
             Path(__file__).with_name("c3_opportunity.py"),
             Path("experiments/protocols/GENFP_C3_REACH_2026-12-17.md")]
    return {**e_code(), **{p.name:digest(p) for p in files}}


def checks(device, runner, names):
    bank, ids, p = dataset("train",device)
    model, order = init(0,len(ids),device)
    batch = order[0,:24]
    h, x = bank[ids[batch]], p[batch]
    results = {}
    for arm in names:
        model.zero_grad(set_to_none=True)
        rates = runner(h,x,arm,model)
        torch.testing.assert_close(rates, original(h,x,"use_post_net",model), rtol=1e-12, atol=1e-12)
        loss_parts(rates).sum().backward()
        assert all(torch.isfinite(param.grad).all() for param in model.parameters())
        grad = float(model.read[-1].weight.grad.norm())
        assert grad>0
        results[arm+"_grad"] = grad
    with torch.no_grad():
        model.read[-1].weight.normal_(0.,.1)
    for arm in names:
        r,states,_ = runner(h,x,arm,model,trace=True)
        good = r[:,:,:C]>=TARGET-1e-8
        assert not (good[:,:-1] & ~good[:,1:]).any()
        assert states.min()>=-1e-10 and states.max()<=1+1e-10
        assert states.diff(dim=1).abs().sum(2).max()<=10+1e-8
        perm = torch.cat((torch.randperm(C), C+torch.randperm(C))).to(device)
        rp = runner(h[:,perm][:,:,perm],x[:,perm],arm,model)
        torch.testing.assert_close(rp,r[:,:,perm],atol=1e-7,rtol=1e-6)
        x0 = torch.full_like(x[:2],.6,requires_grad=True)
        v = torch.randn_like(x0)
        def fn(u):
            return runner(h[:2],u,arm,model,steps=3)[:,-1].mean()
        grad = (torch.autograd.grad(fn(x0),x0)[0]*v).sum()
        fd = (fn(x0+1e-7*v)-fn(x0-1e-7*v))/2e-7
        torch.testing.assert_close(grad,fd,rtol=2e-4,atol=5e-7)
        results[arm+"_fd"] = float((grad-fd).detach().abs())
    return results


def specific(device):
    bank,ids,x = dataset("valid",device)
    s = Refresh(bank[ids[:50]])
    p = x[:50]
    obs = s.observe(p)
    f,cap,d = inputs(s,p,obs,"help")
    ref = inputs(s,p,obs,"raw")[0]
    torch.testing.assert_close(f[:,:,:12],ref[:,:,:12])
    torch.testing.assert_close(f[:,:,15:],ref[:,:,15:])
    ok = (obs[2] >= -1e-12).all(1)
    torch.testing.assert_close(f[ok],ref[ok],atol=1e-9,rtol=1e-8)
    error = (obs[2]+mv(s.k,d)-s.observe(p+d)[2]).abs().max().item()
    assert error<1e-9 and (~ok).any() and ok.any()
    return {"affine":error}


def references():
    ref = {}
    for (arm,seed),net in models().items():
        if arm in ("now_scale","post_scale","post_write"):
            ref[arm,seed] = partial(trajectory,arm=arm,model=net,trace=True)
    for (arm,seed),net in load_networks(WORK,MODES,e_code(),"cuda").items():
        ref[arm,seed] = partial(original,mode=arm,net=net,trace=True)
        if arm=="use_post_net":
            for variant in ("cycle","help"):
                ref["frozen_"+variant,seed] = partial(run,mode=variant,net=net,trace=True)
    for arm in ("use_post_price","use_now_load"):
        ref[arm,-1] = partial(original,mode=arm,trace=True)
    return ref


def total(folder):
    table = requirements(folder)
    save(folder/"joint.csv",table)
    for row in table:
        if row["reference"] in ("now_scale","use_post_net"):
            print(row["target"],row["reference"],row["joint"],*np.round(
                [row[k] for k in ("A_delta","A_low","B_mean","B_lo","C_mean","C_lo")],4))


def launch(module,folder,names,runner,code,extra,scorer):
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd",choices=("gate","train","launch","valid"))
    parser.add_argument("args",nargs="*")
    args = parser.parse_args()
    if args.cmd=="gate":
        folder.mkdir(exist_ok=True)
        result = {dev:{**checks(dev,runner,names), **extra(dev)} for dev in ("cpu","cuda")}
        print(result)
        (folder/"gate.json").write_text(json.dumps(dict(**result,code=code()),indent=2))
        return
    assert json.loads((folder/"gate.json").read_text())["code"]==code()
    if args.cmd=="launch":
        schedule(module,folder,names,args.args)
    elif args.cmd=="train":
        for task in args.args:
            assert task.rsplit("_",1)[0] in names
            train(folder,task,runner,loss_parts,code())
    else:
        scorer()


def score():
    ref = references()
    for (arm,seed),net in load_networks(OUT,D1,stamp(),"cuda").items():
        ref[arm,seed] = partial(run,mode=arm,net=net,trace=True)
    evaluate(DATA/"valid.npz", OUT/"valid",ref,list(D1),False)
    total(OUT/"valid")


if __name__=="__main__":
    launch(__spec__.name, OUT, D1,run,stamp,specific,score)

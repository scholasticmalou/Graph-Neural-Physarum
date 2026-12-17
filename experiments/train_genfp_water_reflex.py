"""One zero-initialized pre-GRU path to the bounded action. A2 otherwise unchanged."""
import argparse
import copy
import json
from pathlib import Path
from statistics import fmean
from time import monotonic

import torch
from torch import nn

import train_genfp_water_a2 as a


def model_for(seed, device="cpu"):
    model=a.archived_model(Path("archived_w1"),"probe",seed,device,dual=False)
    base=json.loads(Path(f"prior/out/switch{seed}/manifest.json").read_text())
    assert a.sha256_tensors(model.state_dict())==base["initial"]
    with torch.random.fork_rng(devices=[]):
        model.reflex=nn.Linear(32,1,bias=False).to(model.readout.weight)
    nn.init.zeros_(model.reflex.weight)
    return model


def verify(model,g,pipes):
    base=copy.deepcopy(model)
    del base.reflex
    assert sum(p.numel() for p in model.parameters())-sum(p.numel() for p in base.parameters())==32
    recorded=[]
    def trace(m):
        states=[]
        hook=m.register_forward_hook(lambda _,args,out:states.append(tuple(x.detach() for x in out)))
        try:
            loss,_,_=a.continuation(m,g,pipes,True)
            loss.backward()
            recorded.append((states,loss.detach()))
        finally:
            hook.remove()
    trace(base)
    trace(model)
    (old,l0),(new,l1)=recorded
    assert len(old)==len(new)==30 and torch.equal(l0,l1)
    for pair,other in zip(old,new,strict=True):
        assert all(torch.equal(x,y) for x,y in zip(pair,other,strict=True))
    for k,p in base.named_parameters():
        q=model.get_parameter(k)
        assert (p.grad is None and q.grad is None) or torch.equal(p.grad,q.grad)
    norm=model.reflex.weight.grad.norm().item()
    assert norm>0 and norm<float("inf")
    model.zero_grad(set_to_none=True)
    return norm


def train(seed,device):
    a.enable_strict_determinism(3+100*seed)
    model=model_for(seed,device).train()
    meta=json.loads(Path(f"prior/out/switch{seed}/manifest.json").read_text())
    graphs=a.verify_panels(a.PANEL,device)[0]["train"]
    assert a.schedule(graphs[0],seed)==meta["schedule"]
    assert meta["lr"]==a.LR and meta["panel"]==a.sha256_file(a.PANEL)
    first=meta["schedule"][0][0]
    grads=[verify(model,g.slice(torch.tensor(first["ids"],device=device)),
                  torch.tensor(first["pipes"],device=device)) for g in graphs]
    print("bitwise",device,seed,grads,flush=True)
    if device=="cuda":
        return
    root=Path(f"out/reflex{seed}")
    root.mkdir()
    opt=torch.optim.AdamW(model.parameters(),lr=a.LR,weight_decay=a.WEIGHT_DECAY)
    history=[]
    for epoch,schedule in enumerate(meta["schedule"],1):
        tic=monotonic()
        losses=[]
        under=spent=0
        for b in schedule:
            for g in graphs:
                opt.zero_grad(set_to_none=True)
                loss,n,cap=a.continuation(model,g.slice(torch.tensor(b["ids"])),torch.tensor(b["pipes"]),True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),a.GRAD_CLIP,error_if_nonfinite=True)
                opt.step()
                losses.append(loss.item())
                under+=n
                spent+=cap
        assert len(losses)==16
        log=dict(epoch=epoch,updates=16*epoch,loss=fmean(losses),under=under,spent_cap=spent,
                 seconds=monotonic()-tic,norm=model.reflex.weight.detach().norm().item())
        history.append(log)
        a._write_json(root/"history.json",history)
        print(seed,log,flush=True)
    path=root/"e12.pt"
    torch.save(model.state_dict(),path)
    assert len(history)==12 and log["norm"]>0
    a._write_json(root/"manifest.json",dict(meta,arm="reflex",weights=a.sha256_file(path),
                                          history=history,bitwise_grad_norms=grads))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("seed",type=int)
    parser.add_argument("device",choices=("cpu","cuda"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    train(args.seed,args.device)

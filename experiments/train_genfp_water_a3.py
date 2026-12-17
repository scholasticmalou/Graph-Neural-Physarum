"""Replay A2 training cuts exactly; fit a cold-start GRU on the same materials."""
import argparse
import json
from pathlib import Path
from statistics import fmean
from time import monotonic, sleep

import torch

import train_genfp_water_a2 as a
from src.determinism import enable_strict_determinism, sha256_file, sha256_tensors


def run(seed, arm):
    torch.set_num_threads(1)
    enable_strict_determinism(3+100*seed)
    graphs=a.verify_panels(a.PANEL,"cpu")[0]["train"]
    root=Path("prior/out")/f"switch{seed}"
    meta=json.loads((root/"manifest.json").read_text())
    assert sha256_file(root/"e12.pt")==meta["weights"]
    model=a.archived_model(Path("archived_w1"),"probe",seed,"cpu",dual=False)
    model.train()
    assert sha256_tensors(model.state_dict())==meta["initial"]
    assert a.schedule(graphs[0],seed)==meta["schedule"]
    assert sha256_file(a.PANEL)==meta["panel"] and a.LR==meta["lr"]
    out=Path("out")/f"{arm}{seed}"
    out.mkdir()
    opt=torch.optim.AdamW(model.parameters(),lr=a.LR,weight_decay=a.WEIGHT_DECAY)
    hashes,logs=[],[]
    for epoch,order in enumerate(meta["schedule"],1):
        tic=monotonic()
        losses=[]
        under=spent=0
        for b in order:
            ids,pipes=torch.tensor(b["ids"]),torch.tensor(b["pipes"])
            for graph in graphs:
                g=graph.slice(ids)
                opt.zero_grad(set_to_none=True)
                path=Path("starts")/f"{seed}_{len(hashes):03d}.pt"
                if arm=="replay":
                    x,h=a.prefix(model,g,a.prepare_topology(g))
                    assert h.count_nonzero() and not path.exists()
                    torch.save((x.clone(),tuple(h.shape)),path.with_suffix(".tmp"))
                    path.with_suffix(".tmp").rename(path)
                else:
                    while not path.exists():
                        if monotonic()-tic>300:
                            raise TimeoutError(path)
                        sleep(.1)
                    x,shape=torch.load(path,weights_only=True)
                    h=x.new_zeros(shape)
                hashes.append(sha256_tensors({"start":x,"pipes":pipes,"ids":ids}))
                loss,n,exhausted=a.continuation(model,g,pipes,True,cut=(x,h))
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),a.GRAD_CLIP,error_if_nonfinite=True)
                if len(hashes)==1:
                    assert norm>0 and model.memory.weight_hh.grad.count_nonzero()
                opt.step()
                losses.append(loss.item())
                under+=n
                spent+=exhausted
        log=dict(epoch=epoch,updates=len(hashes),loss=fmean(losses),under=under,
                 spent_cap=spent,seconds=monotonic()-tic)
        print(arm,seed,log,flush=True)
        for key in ("epoch","updates","under","loss","spent_cap"):
            if arm=="replay" or key not in ("loss","spent_cap"):
                assert meta["history"][epoch-1][key]==log[key],key
        logs.append(log)
        a._write_json(out/"history.json",logs)
    assert len(hashes)==192
    if arm=="replay":
        saved=torch.load(root/"e12.pt",weights_only=True)
        assert sha256_tensors(saved)==sha256_tensors(model.state_dict())
    path=out/"e12.pt"
    torch.save(model.state_dict(),path)
    a._write_json(out/"manifest.json",dict(meta,arm=arm,history=logs,starts=hashes,
                                          weights=sha256_file(path),source=meta["weights"]))
    print("verified",arm,seed,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=["replay","cold"])
    p.add_argument("seed",type=int,choices=[0,1])
    args=p.parse_args()
    run(args.seed,args.arm)

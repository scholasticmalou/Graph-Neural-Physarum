"""A2: matched static versus single-incident continuation of the original W1."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np
import torch

from benchmark_np_water_anchors import ANCHORS, anchor_loss, water_score
from genfp_water_d2 import ADAPTER, CAP, RATIO, STEPS, TOL, cap, tv
from run_genfp_water_d2 import fields, propose
from run_genfp_water_w1 import verify_panels
from run_neural_physarum_v2 import BATCH_SIZE, GRAD_CLIP, WEIGHT_DECAY, _write_json
from src.determinism import enable_strict_determinism, sha256_file, sha256_tensors
from src.hanoi_hydraulics import HW_KAPPA, track_gga_calls
from src.neural_physarum_v2 import rollout, uniform_native_shares
from src.physical_observables import prepare_topology
from train_genfp_water_w1_dual import archived_model, W1_HASHES


EPOCHS, LR = 12, .00025
ARMS = ("static", "switch")
PANEL = Path("panels.pt")


def schedule(eq,seed):
    rng = np.random.default_rng(64120+seed)
    mask = (eq.edge_mask & eq.non_bridge_mask).cpu().numpy()
    assert mask.shape[0]==64 and mask.any(1).all()
    pipes = np.array([np.resize(rng.permutation(np.flatnonzero(row)),EPOCHS) for row in mask])
    epochs=[]
    for t in range(EPOCHS):
        order=rng.permutation(64).reshape(-1,BATCH_SIZE)
        epochs.append([{"ids":ix.tolist(),"pipes":pipes[ix,t].tolist()} for ix in order])
    return epochs


def condition(g,x,ids,switched):
    chart=ADAPTER.coordinates(g)
    locked=torch.zeros_like(g.edge_mask)
    if not switched:
        return chart,g,locked
    locked.scatter_(1,ids[:,None],True)
    if (locked & ~(g.edge_mask & g.non_bridge_mask)).any():
        raise ValueError("Unlisted training fault")
    chart.lower[locked]=x[locked]
    chart.upper[locked]=x[locked]
    chart.require_feasible(x)
    elevation=torch.zeros_like(g.node_mask,dtype=x.dtype) if g.elevations is None else g.elevations
    live=replace(g,h_min=(g.h_min-10.).clamp_min(0.),
                 h_min_node=torch.maximum(g.effective_h_min()-10.,elevation),
                 lengths=torch.where(locked,g.lengths*RATIO**(-HW_KAPPA),g.lengths))
    return chart,live,locked


@torch.no_grad()
def prefix(model,g,top):
    chart=ADAPTER.coordinates(g)
    x=x0=uniform_native_shares(chart)
    policy=model.bind_graph(g,top)
    h=None
    for _ in range(STEPS):
        a,h=policy(fields(g,chart,top,x),top,h,chart,x,x0)
        x=propose(x,a,chart)
    return x,h


def continuation(model,g,ids,switched,check=False,*,cut=None):
    top=prepare_topology(g)
    start,h=prefix(model,g,top) if cut is None else cut
    assert not start.requires_grad and not h.requires_grad
    chart,live,locked=condition(g,start,ids,switched)
    policy=model.bind_graph(live,top)
    with torch.no_grad():
        reference=water_score(start,chart,live,ADAPTER)
        if check:
            baseline=rollout(model.bind_graph(g,top),ADAPTER.coordinates(g),g,steps=STEPS,topology=top)
            torch.testing.assert_close(start,baseline.shares[-1],atol=1e-11,rtol=1e-10)
            assert h.count_nonzero() and (reference["total"]>0).all()
            if switched:
                from audit_genfp_water_d2 import direct
                with track_gga_calls() as audit:
                    physical=direct(start,chart,locked,replace(live,lengths=g.lengths))
                assert audit.nominal_calls==audit.total_calls==1
                for k in ("total","nom_max_deficit","nom_diss_kw"):
                    torch.testing.assert_close(physical[k],reference[k],atol=1e-7,rtol=1e-8)
            else:
                assert not locked.any() and live is g
    x=start
    remaining=x.new_full((len(x),),CAP)
    outcomes=[]
    for step in range(1,STEPS+1):
        action,h=policy(fields(live,chart,top,x),top,h,chart,x,start)
        y=propose(x,action,chart)
        active=remaining>1e-12
        y=torch.where(active[:,None],cap(x,y,remaining),x)
        remaining=remaining-tv(x,y)
        x=y
        if check:
            chart.require_feasible(x)
            assert torch.equal(x[locked],start[locked]) and remaining.min()>=-1e-12
        if step in ANCHORS:
            outcomes.append(water_score(x,chart,live,ADAPTER)["total"])
    loss=anchor_loss(torch.stack(outcomes)/reference["total"].detach())
    if not loss.isfinite() or remaining.min() < -1e-12 or not torch.equal(x[locked],start[locked]):
        raise ValueError("Invalid A2 continuation")
    return loss, int((reference["nom_max_deficit"]>TOL).sum()), int((remaining<=1e-12).sum())


def gate(graphs,device):
    model=archived_model(Path("archived_w1"),"probe",0,device,dual=False)
    initial=sha256_tensors(model.state_dict())
    batch=schedule(graphs[0],0)[0][0]
    pipes=torch.tensor(batch["pipes"],device=device)
    logs=[]
    for head,graph in enumerate(graphs):
        g=graph.slice(torch.tensor(batch["ids"],device=device))
        for switched in (False,True):
            model.zero_grad(set_to_none=True)
            tic=perf_counter()
            with track_gga_calls() as calls:
                loss,n,spent=continuation(model,g,pipes,switched,True)
                loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),GRAD_CLIP,error_if_nonfinite=True)
            assert norm>0 and model.memory.weight_hh.grad.count_nonzero()
            assert calls.n1_calls==0 and calls.nominal_calls==3*STEPS+1+len(ANCHORS)
            assert calls.other_calls==3*STEPS*head
            logs.append(dict(head=head,switched=switched,seconds=perf_counter()-tic,
                             separate_diameter_check=int(switched),
                             grad_norm=float(norm),calls=calls.to_dict(),loss=loss.item()))
            print(device,head,switched,logs[-1]["seconds"],loss.item(),flush=True)
    assert sha256_tensors(model.state_dict())==initial
    _write_json(Path(f"out/gate_{device}.json"),logs)


def train(graphs,args):
    model=archived_model(Path("archived_w1"),"probe",args.seed,args.device,dual=False)
    model.train()
    initial=sha256_tensors(model.state_dict())
    epochs=schedule(graphs[0],args.seed)
    out=Path("out")/f"{args.arm}{args.seed}"
    out.mkdir(exist_ok=False)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WEIGHT_DECAY)
    logs=[]
    for epoch,order in enumerate(epochs,1):
        start=perf_counter()
        losses=[]
        under=spent=0
        for b in order:
            ids=torch.tensor(b["ids"],device=args.device)
            pipes=torch.tensor(b["pipes"],device=args.device)
            for g in graphs:
                opt.zero_grad(set_to_none=True)
                loss,n,exhausted=continuation(model,g.slice(ids),pipes,args.arm=="switch")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),GRAD_CLIP,error_if_nonfinite=True)
                opt.step()
                losses.append(loss.item())
                under+=n
                spent+=exhausted
        assert len(losses)==16
        logs.append(dict(epoch=epoch,updates=16*epoch,loss=fmean(losses),under=under,
                         spent_cap=spent,seconds=perf_counter()-start))
        _write_json(out/"history.json",logs)
        print(args.arm,args.seed,logs[-1],flush=True)
    path=out/"e12.pt"
    torch.save(model.cpu().state_dict(),path)
    _write_json(out/"manifest.json",dict(arm=args.arm,seed=args.seed,history=logs,schedule=epochs,
                base=W1_HASHES["probe"][args.seed],panel=sha256_file(PANEL),initial=initial,
                device=args.device,lr=LR,updates=192,weights=sha256_file(path)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arm",choices=("gate",*ARMS))
    parser.add_argument("--seed",type=int,choices=(0,1),default=0)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=parser.parse_args()
    torch.set_num_threads(1)
    enable_strict_determinism(3+100*args.seed)
    graphs=verify_panels(PANEL,args.device)[0]["train"]
    if args.arm=="gate":
        gate(graphs,args.device)
    else:
        for device in ("cpu","cuda"):
            assert len(json.loads(Path(f"out/gate_{device}.json").read_text()))==4
        train(graphs,args)

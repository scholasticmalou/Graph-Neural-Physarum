"""Checkpointed U16-C training. The fit process never opens a validation or scoring packet."""
from dataclasses import replace
import argparse
import json
from pathlib import Path
from time import perf_counter
import torch

from experiments.baselines.two_domain_data import BASE, SPEC, sha, unpack, batches, Water, Microvascular
from experiments.baselines.external_graph import DesignGraph, Predictor, repair
from experiments.baselines.external_learning import CDU, optimizers, cdu_step, update
from experiments.baselines.external_admission import AUTHOR, load_author_solver

SPLIT = "1a5535fd10571b835162c15de8b9373fddf6b49d4c19ba4eec88e04a4604f0e4"
FIT = Path("fit")
SOURCE = Path(__file__).parent


def verify():
    path = BASE/"manifest.json"
    assert sha(path)==SPLIT
    seal = json.loads(path.read_bytes())
    assert sha(SPEC)==seal["spec"] and sha(SOURCE/"two_domain_data.py")==seal["builder"]
    assert json.loads(Path("gate1/status.json").read_bytes())["passed"]==35
    return dict(data=SPLIT,spec=seal["spec"],sources={f:sha(SOURCE/f) for f in
                ("external_graph.py","external_learning.py","fit_external.py","two_domain_data.py","fsnet_water.py")})


def on_device(ds,device):
    if device=="cpu":
        return ds
    g = ds.batch.to(device)
    if isinstance(ds,Water):
        co = replace(ds.chart,lengths=g.lengths,budget=g.budget,edge_mask=g.edge_mask)
        return Water(g,co,ds.initial.to(device),head_scale=70.)
    return Microvascular(g,ds.initial.to(device),occlusion=ds.occlusion.to(device))


def create(kind,seed,device):
    torch.manual_seed(seed)
    model = (CDU(20) if kind=="micro" else Predictor(20)).double().to(device)
    opts = optimizers(model) if kind=="micro" else (torch.optim.Adam(model.parameters(),lr=.0005),)
    return model,opts


def train_batch(ds,task,model,opts,author):
    graph = DesignGraph(ds,task)
    if author is None:
        logs = [cdu_step(model,graph,opts,p) for p in (True,False,False,False,False,False)]
        assert graph.bills==69
        loss = logs[0]["loss"]
        grad = max(v["grad"] for v in logs)
        extra = dict(dual=logs[-1]["loss"],mu=logs[0]["meta"],nu=logs[-1]["meta"])
    else:
        z = model(graph)
        result,reg,problem = repair(graph,z,author,training=True)
        obs = graph.measure(result)
        value = obs.cost.mean()+reg
        grad = update(value,model.parameters(),opts[0])
        loss = float(value.detach())
        extra = dict(reg=float(reg.detach()),repair_grad=problem.derivatives)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ArithmeticError("Nonfinite weights")
    return dict(loss=loss,grad=grad,n=len(ds.initial),calls=graph.bills*len(ds.initial),**extra)


def save(path,data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,allow_nan=False))
    tmp.replace(path)


def run(kind,seed,device,pilot=False):
    assert __debug__
    torch.set_num_threads(1)
    pin = verify()
    data = unpack(kind+"_train")
    model,opts = create(kind,seed,device)
    author = load_author_solver(AUTHOR) if kind=="water" else None
    folder = FIT/f"{kind}{seed}"
    if pilot:
        times = []
        for ds,task in list(batches(data,kind,0,seed))[:2]:
            ds = on_device(ds,device)
            tick = perf_counter()
            row = train_batch(ds,task,model,opts,author)
            times.append(dict(seconds=perf_counter()-tick,**row))
        report = dict(pin=pin,times=times,peak_mb=torch.cuda.max_memory_allocated()/1.e6 if device=="cuda" else 0.)
        path = Path(f"pilot_{kind}_{device}.json")
        save(path,report)
        print(path, [z["seconds"] for z in times],report["peak_mb"],flush=True)
        return
    for dev in ("cpu","cuda"):
        assert json.loads(Path(f"pilot_{kind}_{dev}.json").read_bytes())["pin"]==pin
    folder.mkdir(parents=True,exist_ok=True)
    last = folder/"last.pt"
    completed,history = 0,[]
    if last.exists():
        state = torch.load(last,map_location=device,weights_only=True)
        assert state["pin"]==pin and (state["kind"],state["seed"],state["device"])==(kind,seed,device)
        completed,history = state["epochs"],state["history"]
        model.load_state_dict(state["model"])
        for opt,saved in zip(opts,state["optimizer"],strict=True):
            opt.load_state_dict(saved)
    for epoch in range(completed,24):
        torch.manual_seed(261600+100*seed+epoch)
        tick = perf_counter()
        updates = []
        for ds,task in batches(data,kind,epoch,seed):
            updates.append(train_batch(on_device(ds,device),task,model,opts,author))
        assert sum(z["n"] for z in updates)==128
        stamp = dict(epoch=epoch+1,seconds=perf_counter()-tick,updates=updates)
        history.append(stamp)
        state = dict(pin=pin,seed=seed,kind=kind,device=device,epochs=epoch+1,history=history,
                     model=model.state_dict(),optimizer=[opt.state_dict() for opt in opts])
        tmp = last.with_suffix(".tmp")
        torch.save(state,tmp)
        tmp.replace(last)
        save(folder/"history.json",history)
        print(kind,seed,epoch+1,round(stamp["seconds"],3),sum(z["calls"] for z in updates),flush=True)
    assert len(history)==24
    end = folder/"end.pt"
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},end)
    save(folder/"complete.json",dict(pin=pin,kind=kind,seed=seed,epochs=len(history),device=device,
         weights=sha(end),history=sha(folder/"history.json"),params=sum(p.numel() for p in model.parameters()),
         calls=sum(z["calls"] for row in history for z in row["updates"]),
         seconds=sum(row["seconds"] for row in history)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind",choices=["water","micro"])
    p.add_argument("seed",type=int,choices=[0,1])
    p.add_argument("device",choices=["cpu","cuda"])
    p.add_argument("--pilot",action="store_true")
    run(**vars(p.parse_args()))

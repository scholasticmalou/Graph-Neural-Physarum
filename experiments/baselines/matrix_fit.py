"""U18: training and admission for the missing graph baseline cells."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from experiments.baselines import two_domain_data as old, transfer_data as new
from experiments.baselines.external_admission import AUTHOR, load_author_solver, permute
from experiments.baselines.external_learning import (
    CDU, PolynomialBlock, cdu_step, dual_target, optimizers, penalty_update, primal_loss, update,
)
from experiments.baselines.fit_external import save, SPLIT
from experiments.baselines.transfer_fit import Predictor, PublicGraph, batch as fs_batch
from src.determinism import sha256_file as sha

CELLS = ("cdu_function","cdu_water","cdu_heat","fs_micro",
         "pdl_function","pdl_water","pdl_micro","pdl_heat")
EPOCHS = dict(function=16, water=24, micro=24, heat=8)
CYCLE = dict(function=2, water=2, micro=12, heat=8)
ROOT = Path("matrix")
SPEC = Path("experiments/protocols/GENFP_U18_MATRIX_2026-12-16.md")
SEAL = "cd05a73a823f0a1b26d0f1ffa9cd8e888218b4ceb3ddeff055dc04d4debeba6a"


def read(path):
    return json.loads(path.read_bytes())


def pin():
    legacy, current = old.BASE/"manifest.json",new.DIR/"seal.json"
    assert sha(legacy)==SPLIT and sha(current)==SEAL
    assert read(legacy)["public"]==read(current)["public"]
    sources = ("external_graph","external_learning","transfer_fit","two_domain_data",
               "transfer_data","fsnet_water","matrix_fit")
    return dict(u16=SPLIT,u17=SEAL,protocol=sha(SPEC),solver=sha(AUTHOR),
                scripts={s:sha(Path(__file__).with_name(s+".py")) for s in sources})


def train_data(domain):
    return old.unpack(domain+"_train") if domain in ("water","micro") else new.suite(domain,"train")


def batches(cell,data,epoch,seed):
    method,domain = cell.split("_")
    iterator = old.batches if domain in ("water","micro") else new.batches
    args = (data,domain) if iterator is old.batches else (domain,data)
    for ds,task in iterator(*args,epoch,seed):
        if method=="cdu" and domain=="function" and not ds.service.mask.any():
            continue
        yield ds,task


def init(method,seed):
    torch.manual_seed(seed)
    if method=="cdu":
        model = CDU(20).double()
        return model,None,optimizers(model)
    net = Predictor(20).double()
    optim = torch.optim.Adam(net.parameters(),lr=.0005)
    if method=="fs":
        return net,None,(optim,)
    if method!="pdl":
        raise ValueError(method)
    dual = PolynomialBlock(20,32).double()
    nn.init.zeros_(dual.out.weight)
    nn.init.zeros_(dual.out.bias)
    return net,dual,(optim,torch.optim.Adam(dual.parameters(),lr=.0005))


def multiplier(net,g):
    return net(g,g.static).clamp_min(0.)*g.constraint


def pdl_step(net,dual,opt,g,rho,teacher=None):
    if teacher is None:
        with torch.no_grad():
            lam = multiplier(dual,g)
        y = g.measure(net(g))
        loss = primal_loss(y.cost,y.violation,lam,rho,False)
        norm = update(loss,net.parameters(),opt[0])
        return dict(loss=float(loss.detach()),grad=norm)
    with torch.no_grad():
        old_lam = multiplier(teacher,g)
        y = g.measure(net(g))
        target,v = dual_target(old_lam,y.violation,rho,False)
    assert not target.requires_grad and not target[~g.constraint].any()
    # Eq. 7 fits the regression output to the nonnegative proximal target. Clipping the
    # trainable regressor here would trap a negative output even for a positive target.
    predicted = dual(g,g.static)*g.constraint
    error = (predicted-target).norm(dim=1).mean()
    opt[1].zero_grad(set_to_none=True)
    error.backward()
    norm = torch.nn.utils.clip_grad_norm_(dual.parameters(),float("inf"),error_if_nonfinite=True)
    if error.detach()>1.e-10 and not norm>0:
        raise ArithmeticError("Nonzero dual error without a training signal")
    if norm>0:
        opt[1].step()
    return dict(loss=float(error.detach()),grad=float(norm),residual=v,
                positive=int((predicted.detach()>0).sum()),objects=int(g.constraint.sum()),
                positive_targets=int((target>0).sum()),old_positive=int((old_lam>0).sum()),
                target_max=float(target.max()),inactive=bool(norm==0))


def cdu_batch(net,opts,g):
    logs = [cdu_step(net,g,opts,k==0) for k in range(6)]
    assert g.bills==69
    return dict(grad=logs[0]["grad"],loss=logs[0]["loss"],dual=logs[-1]["loss"],
                dual_grad=max(r["grad"] for r in logs[1:]),mu=logs[0]["meta"],nu=logs[-1]["meta"])


def check_graph(net,dual,g):
    other,order = permute(g)
    with torch.no_grad():
        if isinstance(net,CDU):
            lam = g.random_multiplier()
            z = net.propose(g,lam)[-1]
            swap = net.propose(other,lam[:,order])[-1]
        else:
            z,swap = net(g),net(other)
            if dual is not None:
                torch.testing.assert_close(multiplier(dual,other),multiplier(dual,g)[:,order])
        torch.testing.assert_close(swap,z[:,order],atol=1.e-10,rtol=1.e-9)
        x = g.shares(z)
        g.ds.chart.require_feasible(x)
        tv = (x-g.ds.initial).abs().sum(1)/2.
        assert tv.min()>1.e-10
        return float(tv.min())


def pilot(cell):
    method,domain = cell.split("_")
    data = train_data(domain)
    net,dual,opts = init(method,0)
    author = load_author_solver(AUTHOR) if method=="fs" else None
    log = []
    for i,(ds,task) in enumerate(batches(cell,data,0,0)):
        if domain=="function" and method=="pdl" and i<4:
            continue
        if len(log)==(4 if domain=="heat" else 2):
            break
        g = PublicGraph(ds,task)
        tv = check_graph(net,dual,g)
        assert g.constraint.any(1).all()
        t = perf_counter()
        if method=="fs":
            r = fs_batch(ds,task,net,opts[0],author,True)
        elif method=="cdu":
            r = cdu_batch(net,opts,g)
        else:
            before = deepcopy(dual).requires_grad_(False)
            r = pdl_step(net,dual,opts,g,1.)
            assert all(torch.equal(a,b) for a,b in zip(dual.parameters(),before.parameters()))
            snapshot = [p.detach().clone() for p in net.parameters()]
            d = pdl_step(net,dual,opts,g,1.,before)
            assert all(torch.equal(a,b) for a,b in zip(snapshot,net.parameters()))
            r.update(dual_grad=d["grad"],target_max=d["target_max"])
        if method!="fs":
            r.update(n=len(ds.initial),calls=g.bills*len(ds.initial))
        log.append(dict(tv=tv,seconds=perf_counter()-t,**r))
    assert log and max(r["seconds"] for r in log)<30.
    return log


def gate(cell):
    folder = ROOT/"gate"
    folder.mkdir(parents=True,exist_ok=True)
    tag = pin()
    rows = pilot(cell)
    save(folder/(cell+".json"),dict(pin=tag,cell=cell,rows=rows))
    print(cell,[(round(r["seconds"],3),r["calls"],r.get("dual_grad")) for r in rows],flush=True)


@torch.no_grad()
def max_violation(domain,data,net,teacher,rho):
    worst,calls = 0.,0
    # A complete period includes every condition, even those not drawn in this outer round.
    for epoch in range(CYCLE[domain]):
        for ds,task in batches("pdl_"+domain,data,epoch,0):
            if domain=="function" and not ds.service.mask.any():
                continue
            g = PublicGraph(ds,task)
            _,v = dual_target(multiplier(teacher,g),g.measure(net(g)).violation,rho,False)
            worst = max(worst,v)
            calls += g.bills*len(ds.initial)
    return worst,calls


def fit(cell,seed):
    method,domain = cell.split("_")
    frozen = pin()
    assert read(ROOT/"gate"/(cell+".json"))["pin"]==frozen
    data = train_data(domain)
    net,dual,opts = init(method,seed)
    author = load_author_solver(AUTHOR) if method=="fs" else None
    folder = ROOT/"fit"/(cell+str(seed))
    folder.mkdir(parents=True,exist_ok=True)
    last = folder/"last.pt"
    history,rho,previous = [],1.,None
    if last.exists():
        state = torch.load(last,map_location="cpu",weights_only=True)
        assert (state["pin"],state["cell"],state["seed"])==(frozen,cell,seed)
        net.load_state_dict(state["net"])
        if dual is not None:
            dual.load_state_dict(state["dual"])
        for opt,ck in zip(opts,state["opts"],strict=True):
            opt.load_state_dict(ck)
        history,rho,previous = state["history"],state["rho"],state["previous"]
    epochs = EPOCHS[domain]
    width = epochs//4 if dual is not None else 1
    for start in range(len(history)*width,epochs,width):
        tick = perf_counter()
        info = dict(start=start,width=width,rho=rho,check_calls=0,updates=[])
        teacher = None
        for phase in (("primal","dual") if dual is not None else ("primal",)):
            if phase=="dual":
                teacher = deepcopy(dual).requires_grad_(False)
                v,extra = max_violation(domain,data,net,teacher,rho)
                info.update(worst=v,check_calls=extra)
            for e in range(start,start+width):
                torch.manual_seed(261600+100*seed+e)
                for ds,task in batches(cell,data,e,seed):
                    if phase=="dual" and domain=="function" and not ds.service.mask.any():
                        continue
                    if method=="fs":
                        r = fs_batch(ds,task,net,opts[0],author)
                    else:
                        g = PublicGraph(ds,task)
                        r = (cdu_batch(net,opts,g) if method=="cdu" else
                             pdl_step(net,dual,opts,g,rho,teacher))
                        r.update(n=len(ds.initial),calls=g.bills*len(ds.initial))
                    info["updates"].append(dict(phase=phase,epoch=e,**r))
        if dual is not None:
            rho,previous = penalty_update(rho,v,previous),v
        assert all(p.isfinite().all() for m in (net,dual) if m is not None for p in m.parameters())
        info["seconds"] = perf_counter()-tick
        history.append(info)
        snapshot = dict(pin=frozen,cell=cell,seed=seed,history=history,rho=rho,previous=previous,
                        opts=[o.state_dict() for o in opts],net=net.state_dict(),
                        dual=dual.state_dict() if dual is not None else None)
        tmp = last.with_suffix(".tmp")
        torch.save(snapshot,tmp)
        tmp.replace(last)
        save(folder/"history.json",history)
        print(cell,seed,start+width,round(info["seconds"],3),flush=True)
    totals = Counter()
    for row in history:
        totals["check_calls"] += row["check_calls"]
        for step in row["updates"]:
            totals[step["phase"]] += step["n"]
            totals["update_calls"] += step["calls"]
    assert totals["primal"]==(1024 if cell=="cdu_function" else 128*epochs)
    assert totals["dual"]==(0 if dual is None else 1024 if domain=="function" else 128*epochs)
    end = folder/"end.pt"
    torch.save(net.state_dict(),end)
    save(folder/"complete.json",dict(pin=frozen,seed=seed,cell=cell,epochs=epochs,
         train=totals,seconds=sum(t["seconds"] for t in history),weights=sha(end),
         params=sum(p.numel() for p in net.parameters()),history=sha(folder/"history.json")))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("cell",choices=CELLS)
    p.add_argument("--seed",type=int,choices=[0,1])
    args = p.parse_args()
    if args.seed is None:
        gate(args.cell)
    else:
        fit(args.cell,args.seed)

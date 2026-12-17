"""U16 graph admission. One seed, discarded updates; never a benchmark ranking."""
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys
from time import perf_counter
import traceback

import torch
from torch import nn

from experiments.baselines.external_learning import (CDU, cdu_step, optimizers, dual_target, primal_loss,
                                                       penalty_update, update)
from experiments.baselines.external_graph import DesignGraph, Predictor, PolynomialBlock, repair
from experiments.baselines.fsnet_water import AUTHOR_SOLVER_SHA256, load_author_solver
from experiments.unification.replay_release import case
from src.determinism import sha256_file

AUTHOR = Path("_tmp/baselines_src/fsnet_pinned/external/fsnet/utils/lbfgs.py")
TASKS = Path("archive/genfp_shared_tasks_20261216")
NATIVE = Path("results/GENFP_BASELINE_NATIVE_2026-12-14.json")
ORDER = ("M-D","M-N","M-event","M-M","W-equal","W-unequal","T-radiation",
         "L-function-guard","L-function-plain","L-power")


def read(path):
    return json.loads(path.read_bytes())


def select():
    manifest = TASKS/"manifest.json"
    assert sha256_file(manifest)=="8d5f8a86ccd156a305f36ea6e24da706fd279e79516f6b22d11618490515c265"
    data = read(manifest)
    assert sha256_file(TASKS/"cases.csv")==data["cases"]
    assert sha256_file(TASKS/"public/tasks.pt")==data["public"]
    with (TASKS/"cases.csv").open() as f:
        rows = list(csv.DictReader(f))
    picks = {}
    for r in sorted(rows,key=lambda v:(int(v["nodes"]),v["case"])):
        picks.setdefault((r["task"],int(r["feasible0"])),r)
    assert {k for k,_ in picks}==set(ORDER) and len(picks)==13
    return [picks[k] for k in sorted(picks,key=lambda x:(ORDER.index(x[0]),x[1]))]


def member(obj,i,bs):
    if isinstance(obj,dict):
        return {k:member(v,i,bs) for k,v in obj.items()}
    if isinstance(obj,torch.Tensor):
        if obj.shape[0]!=bs:
            raise ValueError("Not batched")
        return obj[i:i+1].clone()
    return obj


def load_sample(jobs,row):
    name,block,idx = row["case"].split("/")
    fixture = jobs[name]["blocks"][block]
    assert set(fixture)=={"inputs","initial"}
    sample = member(fixture,int(idx),len(fixture["initial"]))
    return case(row["kind"],block,sample)


def report(g,y,z):
    feas = (y.violation<=0.).all()
    # The physical tolerance, not the learning penalty, governs delivery.
    margin = -y.violation[:,g.n:] if g.obj.edge else -y.violation[:,:g.n]
    short = (-margin*g.obj.scale).masked_fill(~g.obj.mask,0.).clamp_min(0.)
    x = g.shares(z)
    g.ds.chart.require_feasible(x)
    return dict(tv=float(.5*(x-g.ds.initial).abs().sum().detach()),relative_loss=float(y.cost.detach()),
                finite=bool(y.cost.isfinite().all()),gap=float(short.max().detach()),
                ok=bool(short.max()<=g.obj.tolerance),strict=bool(feas))


def permute(g):
    # Permute vertices on the combined graph, keeping material and service locations aligned.
    from copy import copy
    order = torch.cat((torch.arange(g.n).flip(0),torch.arange(g.n,g.valid.size(1)).flip(0)))
    other = copy(g)
    other.shift = g.shift[:,order][:,:,order]
    for key in ("valid","constraint","threshold","static","edges"):
        setattr(other,key,getattr(g,key)[:,order])
    return other,order


def snapshot(net):
    return [p.detach().clone() for p in net.parameters()]


def unchanged(net,weights):
    return all(torch.equal(p,w) for p,w in zip(net.parameters(),weights,strict=True))


def cdu_trial(ds,task):
    torch.manual_seed(0)
    g = DesignGraph(ds,task)
    net = CDU(g.static.shape[-1]).double()
    opt = optimizers(net)
    logs = []
    tick = perf_counter()
    for primal in (True,False,False,False,False,False):
        target,keep = (net.primal,net.dual) if primal else (net.dual,net.primal)
        before,old = snapshot(target),snapshot(keep)
        start = g.bills
        info = cdu_step(net,g,opt,primal)
        assert unchanged(keep,old) and not unchanged(target,before)
        assert g.bills-start==(33 if primal else 7)
        logs.append(info)
    train_time = perf_counter()-tick
    train_calls = g.bills
    net.eval()
    tick = perf_counter()
    with torch.no_grad():
        graph = DesignGraph(ds,task)
        lam = graph.random_multiplier()
        result = net(graph,lam)
        duration = perf_counter()-tick
        assert graph.bills==8 and len(result)==7
        other,order = permute(graph)
        out = []
        for i,(z,m,y) in enumerate(result):
            assert (m>=0).all() and not m[~g.constraint].any()
            torch.testing.assert_close(net.propose(other,m[:,order])[-1],z[:,order],atol=1.e-10,rtol=1.e-9)
            if i<6:
                dual = net.dual[i]
                step = dual(other,net.features(other,y.service[:,order],m[:,order]))
                nxt = (m[:,order]+step).relu().masked_fill(~other.constraint,0.)
                torch.testing.assert_close(nxt,result[i+1][1][:,order],atol=1.e-10,rtol=1.e-9)
            out.append(report(graph,y,z))
        assert all(v["finite"] for v in out) and max(v["tv"] for v in out)>1.e-10
        assert not torch.equal(result[0][1],result[-1][1])
    return dict(train_calls=train_calls,train_s=train_time,test_calls=graph.bills,test_s=duration,
                params=sum(p.numel() for p in net.parameters()),log=logs,out=out)


def predict_trial(ds,task,author):
    torch.manual_seed(0)
    g = DesignGraph(ds,task)
    model = Predictor(g.static.size(-1)).double()
    start = snapshot(model)
    opt = torch.optim.Adam(model.parameters(),lr=.0005)
    constrained = bool(g.constraint.any())
    tick = perf_counter()
    z = model(g)
    if constrained:
        result,reg,problem = repair(g,z,author,training=True)
    else:
        result,reg = z,0.
    loss = g.measure(result).cost.mean()+reg
    norm = update(loss,model.parameters(),opt)
    assert not unchanged(model,start)
    training = perf_counter()-tick
    model.eval()
    tick = perf_counter()
    graph = DesignGraph(ds,task)
    with torch.no_grad():
        proposal = model(graph)
    if constrained:
        end,_,search = repair(graph,proposal,author,training=False)
        # First and last residual calls already solve these two candidates.
        torch.testing.assert_close(search.trials[0],graph.shares(proposal))
        torch.testing.assert_close(search.trials[-1],graph.shares(end))
    else:
        end = proposal
        obs = graph.measure(end)
    test = perf_counter()-tick
    with torch.no_grad():
        moved,order = permute(graph)
        torch.testing.assert_close(model(moved),proposal[:,order])
        if constrained:
            # Independent quality checks, never returned to the method.
            audit = DesignGraph(ds,task)
            before,after = [report(audit,audit.measure(t),t) for t in (proposal,end)]
            assert abs(len(search.trials)+1-graph.bills)==0
        else:
            before = after = report(graph,obs,end)
    assert before["tv"]>1.e-10 and before["finite"] and after["finite"]
    return dict(train_calls=g.bills,test_calls=graph.bills,train_s=training,test_s=test,
                params=sum(p.numel() for p in model.parameters()),gradient=norm,before=before,after=after,
                train_grad_calls=problem.derivatives if constrained else 0,
                test_grad_calls=search.derivatives if constrained else 0,
                audit_calls=audit.bills if constrained else 0)


def pdl_trial(ds,task):
    torch.manual_seed(0)
    g = DesignGraph(ds,task)
    net = Predictor(g.static.size(-1)).double()
    dual = PolynomialBlock(g.static.size(-1),32).double()
    nn.init.zeros_(dual.out.weight)
    nn.init.zeros_(dual.out.bias)
    p,d = [torch.optim.Adam(m.parameters(),lr=.0005) for m in (net,dual)]
    previous,rho,log = None,1.,[]
    tick = perf_counter()
    for _ in range(2):
        old = dual(g,g.static).detach().clamp_min(0.)*g.constraint
        current = g.measure(net(g))
        pl = primal_loss(current.cost,current.violation,old,rho,False)
        grad = update(pl,net.parameters(),p)
        with torch.no_grad():
            h = g.measure(net(g))
            target,worst = dual_target(old,h.violation,rho,False)
        pred = dual(g,g.static).clamp_min(0.)*g.constraint
        dl = (pred-target).norm(dim=1).mean()
        dual_grad = update(dl,dual.parameters(),d) if dl.detach()>0 else 0.
        log.append(dict(rho=rho,violation=worst,grad=grad,dual_grad=dual_grad))
        rho,previous = penalty_update(rho,worst,previous),worst
    train_s = perf_counter()-tick
    with torch.no_grad():
        tick = perf_counter()
        graph = DesignGraph(ds,task)
        z = net(graph)
        result = graph.measure(z)
        duration = perf_counter()-tick
        other,order = permute(graph)
        torch.testing.assert_close(net(other),z[:,order])
        torch.testing.assert_close(dual(other,other.static),dual(graph,graph.static)[:,order])
        final = report(graph,result,z)
        assert final["tv"]>1.e-10 and final["finite"] and graph.bills==2
    return dict(train_calls=g.bills,test_calls=graph.bills,train_s=train_s,test_s=duration,log=log,out=final,
                params=sum(p.numel() for p in net.parameters()))


def worker(job):
    method,row = job
    torch.set_num_threads(1)
    data = torch.load(TASKS/"public/tasks.pt",weights_only=True,map_location="cpu")
    ds,task = load_sample(data,row)
    try:
        if method=="CDU":
            result = cdu_trial(ds,task)
        elif method=="PDL":
            result = pdl_trial(ds,task)
        else:
            result = predict_trial(ds,task,load_author_solver(AUTHOR))
        return dict(method=method,row=row,ok=True,result=result)
    except Exception:
        return dict(method=method,row=row,ok=False,error=traceback.format_exc())


def run(directory):
    assert __debug__
    torch.set_num_threads(1)
    assert sha256_file(NATIVE)=="b85400e2d8ea96c32f60d72315465e7a71c872c8094687ee870cdb4874519636"
    assert sha256_file(AUTHOR)==AUTHOR_SOLVER_SHA256
    summary = read(NATIVE)["fsnet_convex_summary"]
    assert all(summary[k]["execution_verified"] for k in ("qp","qcqp","socp"))
    native = read(Path("native_extended.json"))
    assert native["cdu"]["after"]["calls"]==7 and native["cdu"]["feasible_witnesses"]>0
    assert native["pdl"]["after"]["binary"]>=native["pdl"]["after"]["optimum"]
    directory.mkdir(parents=True,exist_ok=False)
    rows = select()
    jobs = [(m,row) for m in ("CDU","FSNet","PDL") for row in rows if
            m=="FSNet" or int(row["objects"])>0]
    assert len(jobs)==35
    with ProcessPoolExecutor(6) as pool:
        results = []
        for i,data in enumerate(pool.map(worker,jobs)):
            results.append(data)
            (directory/f"{i:02d}.json").write_text(json.dumps(data,indent=2,allow_nan=False))
            print(i,data["method"],data["row"]["case"],data["ok"],
                  data.get("error","").splitlines()[-1:] or data["result"]["test_calls"],flush=True)
    files = {f.name:sha256_file(f) for f in directory.glob("*.json")}
    scripts = {str(p):sha256_file(p) for p in Path("experiments/baselines").glob("external_*.py")}
    seal = dict(scripts=scripts,files=files,torch=torch.__version__,passed=sum(d["ok"] for d in results),
                native=sha256_file(Path("native_extended.json")),author=sha256_file(AUTHOR))
    (directory/"status.json").write_text(json.dumps(seal,indent=2))
    if seal["passed"]!=len(jobs):
        raise RuntimeError("See individual errors before advancing")


if __name__=="__main__":
    run(Path(sys.argv[1]))

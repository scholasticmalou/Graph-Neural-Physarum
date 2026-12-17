"""Fixed E24 validation and synthetic-only public scoring for the approved U16-C arms."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.baselines.external_admission import (load_sample, select, TASKS, AUTHOR, load_author_solver)
from experiments.baselines.external_graph import DesignGraph, Repair
from experiments.baselines.fit_external import create, verify, sha, FIT, save, unpack
from experiments.baselines.fsnet_water import SOLVER
from experiments.baselines.service_metrics import numerical, extra_reference
from experiments.baselines.two_domain_data import individual, BASE
from experiments.unification.replay_release import design, load
from experiments.unification.budget_delivery import select as delivered

PUBLIC = None
EXTRA = {}
HASHES = ("652a3e6504e30d2358982842a3d03d0e36b269763456d4ef8009b4947e1bd976",
          "11ed919c6c085071c572afe688fef8a23a6c43bac73559e6922a45f28c561f77")


def read(p):
    return json.loads(p.read_bytes())


@lru_cache(None)
def fitted(kind,seed):
    folder = FIT/f"{kind}{seed}"
    report = read(folder/"complete.json")
    assert report["epochs"]==24 and report["pin"]==verify() and report["seed"]==seed
    assert report["weights"]==sha(folder/"end.pt")
    net, _ = create(kind,seed,"cpu")
    net.load_state_dict(torch.load(folder/"end.pt",map_location="cpu",weights_only=True),strict=True)
    return net.eval().requires_grad_(False)


class SearchRecord(Repair):
    def __init__(self,g):
        super().__init__(g,False)
        self.take = []

    def ineq_resid(self,_,y):
        # The pinned implementation evaluates the line search under no_grad, then
        # evaluates its chosen endpoint again for the next L-BFGS derivative.
        self.take.append(torch.is_grad_enabled() and y.requires_grad)
        return super().ineq_resid(_,y)


def external(kind,ds,task,seed,ix):
    net = fitted(kind,seed)
    author = load_author_solver(AUTHOR) if kind=="water" else None
    torch.manual_seed(161660000+seed*100000+ix)
    start = perf_counter()
    g = DesignGraph(ds,task)
    if kind=="micro":
        with torch.no_grad():
            seq = net(g,g.random_multiplier())
            x = torch.stack([ds.initial,*[g.shares(z) for z,_,_ in seq]])
            accepted = np.ones(8,dtype=bool)
            assert len(x)==g.bills==8
            gradients = 0
    else:
        graph = SearchRecord(g)
        z = net(g)
        raw = g.log0+z[:,g.n:]
        last = author.nondiff_lbfgs_solve(None,raw,graph,config=author.LBFGSConfig(**SOLVER))
        x = torch.stack([ds.initial,*graph.trials])
        accepted = np.array([True,*graph.take])
        assert len(x)==g.bills and accepted[1] and accepted[-1]
        torch.testing.assert_close(x[-1],g.shares(g.lift(last-g.log0,True)))
        gradients = graph.derivatives
        assert gradients==sum(graph.take)
    seconds = perf_counter()-start
    return x,accepted,dict(loaded=g.bills,seconds=seconds,gradient=gradients,reference_solves=0)


@torch.no_grad()
def reference(method,ds,task):
    extra = extra_reference("water",ds)
    if method.startswith("shared"):
        seed = int(method[-1])
        path = Path("models")
        assert sha(path/f"genfp_shared_seed{seed}.pt")==HASHES[seed]
        model = load(path,seed,"cpu")
        start = perf_counter()
        out = design(model,ds,task)
        return out.shares,np.ones(16,dtype=bool),dict(**out.calls,seconds=perf_counter()-start,gradient=0)
    start = perf_counter()
    x,take,_,bill = numerical(ds,task,31 if extra else 16,method=="BT")
    return x,take[:,0].numpy(),dict(**bill,seconds=perf_counter()-start)


@torch.no_grad()
def score(ds,task,x,accepted):
    assert torch.equal(ds.initial,x[0]) and accepted[0]
    values = []
    for i,y in enumerate(x):
        ds.chart.require_feasible(y)
        obs = ds.observe(y,reference=False)
        if not i:
            start = obs
        cost,margin,success = task.score(obs,start)
        obj = obs.equilibrium.service
        gap = (-obj.margin(obs.equilibrium.state)*obj.scale).clamp_min(0.)
        values.append((float(cost),bool(margin>=0),bool(success),float(gap.max()),
                       int((gap>obj.tolerance).sum())))
    cost,ok,win,gap,count = map(np.array,zip(*values))
    return dict(x=x[:,0].numpy(),cost=cost,ok=ok,win=win,gap=gap,count=count,accepted=accepted)


def cuts(data,kind,method,extra):
    j,ok,take = [data[k][:,None] for k in ("cost","ok","accepted")]
    last,best,first,loss = [v[:,0] for v in delivered(j,ok,take)]
    if kind=="micro":
        limits = {"2":2,"4":4,"6":6,"8":8}
    else:
        limits = {str(b):b for b in (2,4,6,8,11,16)}
        limits["full"] = 16 if method.startswith("shared") or not extra else 31
        if method.startswith("FSNet"):
            limits["native"] = len(j)
    output = {}
    for name,limit in limits.items():
        i = min(limit,len(j))-1
        info = dict(attempts=i+1,rejected=int((~take[:i+1]).sum()),first=int(first[i]),
                    held=bool(first[i]>=0 and not loss[i]),losses=int(loss[i]))
        for key,b in (("last",last[i]),("best",best[i])):
            info[key] = dict(at=int(b),ok=bool(b>=0 and ok[b,0]),win=bool(b>=0 and data["win"][b]),
                             cost=float(j[b,0]) if b>=0 else None,gap=float(data["gap"][b]) if b>=0 else None)
        output[name] = info
    return output


def prep(kind,phase):
    global PUBLIC
    if phase=="public":
        select()
        PUBLIC = torch.load(TASKS/"public/tasks.pt",map_location="cpu",weights_only=True)
        with (TASKS/"cases.csv").open() as f:
            return [r for r in csv.DictReader(f) if r["kind"]==kind]
    records = []
    for tag in (("val",) if phase=="val" else ("fresh22","fresh42")):
        d = unpack(kind+"_"+tag)
        for key,ds,task in individual(d,kind,tag):
            _,i,label,stress = key.split("/")
            EXTRA[key] = ds,task
            records.append(dict(case=key,graph=tag+"/"+i,label=label,stress=int(stress),kind=kind,
                                task="W-"+label if kind=="water" else "M-"+label))
    return records


def process(job):
    folder,rows,pin = job
    torch.set_num_threads(1)
    record = folder.with_suffix(".json")
    archive = folder.with_suffix(".npz")
    if record.exists():
        prev = read(record)
        assert prev["pin"]==pin and prev["sha"]==sha(archive)
        return prev["results"]
    raw,results = {},[]
    for ix,row in rows:
        key = row["case"]
        kind = row["kind"]
        ds,task = EXTRA[key] if key in EXTRA else load_sample(PUBLIC,row)
        name = "CDU" if kind=="micro" else "FSNet"
        choices = [name+"0",name+"1"]
        if pin["phase"]=="fresh":
            choices.extend(("shared0","shared1","MD","BT"))
        for method in choices:
            if method.startswith(name):
                x,take,bill = external(kind,ds,task,int(method[-1]),ix)
            else:
                x,take,bill = reference(method,ds,task)
            data = score(ds,task,x,take)
            if "feasible0" in row:
                assert int(row["feasible0"])==int(data["ok"][0])
            elif pin["phase"]=="fresh":
                assert bool(data["ok"][0])!=pin["bad"][key]
            raw.update({key+"/"+method+"/"+k:v for k,v in data.items()})
            results.append(dict(row=row,method=method,cost0=float(data["cost"][0]),
                                ok0=bool(data["ok"][0]),gap0=float(data["gap"][0]),bill=bill,
                                scores=cuts(data,kind,method,extra_reference(kind,ds))))
    np.savez_compressed(archive,**raw)
    save(record,dict(pin=pin,results=results,sha=sha(archive)))
    return results


def main(kind,workers):
    assert __debug__
    torch.set_num_threads(1)
    pin = dict(verify(),scorer=sha(Path(__file__)),weights={})
    for seed in range(2):
        dst = FIT/f"{kind}{seed}"
        assert read(dst/"complete.json")["epochs"]==24
        pin["weights"][str(seed)] = sha(dst/"end.pt")
    for phase in (("val","public","fresh") if kind=="water" else ("val","public")):
        rows = prep(kind,phase)
        prefix = {"val":0,"public":10000,"fresh":20000}[phase]
        batches = list(enumerate(rows,prefix))
        here = dict(pin,phase=phase)
        if phase=="fresh":
            sets = read(BASE/"manifest.json")["groups"]
            here["bad"] = {k:v for key in ("water_fresh22","water_fresh42") for k,v in sets[key]["deficient"].items()}
        dest = Path("assess")/(kind+"_"+phase)
        dest.mkdir(parents=True,exist_ok=True)
        jobs = [(dest/f"run{i:04d}",batches[i:i+6],here) for i in range(0,len(rows),6)]
        results = []
        with ProcessPoolExecutor(workers) as pool:
            for i,part in enumerate(pool.map(process,jobs)):
                results.extend(part)
                if i%10==0:
                    print(kind,phase,len(results),flush=True)
        assert len(results)==len(rows)*(6 if phase=="fresh" else 2)
        save(dest/"complete.json",dict(pin=here,n=len(results),
             files={f.name:sha(f) for f in dest.glob("run*")}))
        print("PASS",kind,phase,len(results),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind",choices=["water","micro"])
    p.add_argument("--workers",type=int,default=8)
    main(**vars(p.parse_args()))

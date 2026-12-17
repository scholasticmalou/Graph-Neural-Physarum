"""U17: one actual solver trace per case, independent re-scoring, no synthetic padding."""
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from experiments.baselines.external_admission import AUTHOR,load_author_solver,TASKS,load_sample,select
from experiments.baselines.transfer_fit import RUN,EPOCHS,verify,PublicGraph,Predictor,save,sha
from experiments.baselines.transfer_data import suite,thermal,linear
from experiments.baselines.eval_external import SearchRecord,read,cuts,score,SOLVER

PUBLIC = None
VALID = {}


@lru_cache(None)
def model(kind,seed):
    folder = RUN/f"{kind}{seed}"
    record = read(folder/"complete.json")
    assert record["epochs"]==EPOCHS[kind] and record["pin"]==verify()
    assert record["weights"]==sha(folder/"end.pt")
    net = Predictor(20).double()
    net.load_state_dict(torch.load(folder/"end.pt",weights_only=True,map_location="cpu"))
    return net.eval().requires_grad_(False)


@lru_cache(None)
def solver():
    return load_author_solver(AUTHOR)


def dispatch(ds,task,net):
    tick = perf_counter()
    g = PublicGraph(ds,task)
    z = net(g)
    if bool(g.constraint.any()):
        repair = SearchRecord(g)
        author = solver()
        y = author.nondiff_lbfgs_solve(None,g.log0+z[:,g.n:],repair,config=author.LBFGSConfig(**SOLVER))
        x = torch.stack([ds.initial,*repair.trials])
        accept = np.array([True,*repair.take])
        assert accept[1] and accept[-1] and sum(accept)==repair.derivatives+1
        torch.testing.assert_close(g.shares(g.lift(y-g.log0,True)),x[-1])
        gradients = repair.derivatives
    else:
        g.measure(z)
        x = torch.stack([ds.initial,g.shares(z)])
        accept = np.ones(2,bool)
        gradients = 0
    assert len(x)==g.bills
    return x,accept,dict(loaded=g.bills,gradient=gradients,seconds=perf_counter()-tick)


def validation(kind):
    items = suite(kind,"valid")
    for i,entry in enumerate(items):
        if kind=="heat":
            for j,net in enumerate(entry):
                yield f"h{i}_{j}",thermal(net)
        elif kind=="function":
            for guard in (False,True):
                for w in (1.,0.):
                    yield f"f{i}_{int(guard)}_{w}",linear([entry],guard=guard,weights=[w])
        else:
            for gamma in (.5,1.5):
                yield f"p{i}_{gamma}",linear([entry],gamma)


def evaluate(job):
    folder,block,pin = job
    torch.set_num_threads(1)
    file = folder.with_suffix(".json")
    path = folder.with_suffix(".npz")
    if file.exists():
        record = read(file)
        assert record["pin"]==pin and record["sha"]==sha(path)
        return len(record["rows"])
    results,raw = [],{}
    for row in block:
        key,kind = row["case"],pin["kind"]
        ds,task = VALID[key] if pin["partition"]=="valid" else load_sample(PUBLIC,row)
        for seed in range(2):
            x,take,bill = dispatch(ds,task,model(kind,seed))
            values = score(ds,task,x,take)
            if "feasible0" in row:
                assert bool(int(row["feasible0"]))==values["ok"][0]
            outcomes = cuts(values,kind,"FSNet",kind=="heat")
            if kind=="function":
                # Both physical components are evaluated at the identical returned material.
                unique = set(v[k]["at"] for v in outcomes.values() for k in ("best","last"))
                parts = {}
                for t in sorted(unique):
                    if t>=0:
                        obs = ds.observe(x[t],reference=False)
                        parts[t] = dict(p=float(obs.power[0]),u=float(obs.potential[0]))
                for v in outcomes.values():
                    for k in ("best","last"):
                        v[k].update(parts.get(v[k]["at"],{}))
                bill["extra_score"] = len(parts)
            bill["rescore"] = len(x)
            raw.update({key+"/"+str(seed)+"/"+k:v for k,v in values.items()})
            results.append(dict(row=row,seed=seed,initial=bool(values["ok"][0]),bill=bill,
                                scores=outcomes,cost0=float(values["cost"][0])))
    np.savez_compressed(path,**raw)
    save(file,dict(pin=pin,sha=sha(path),rows=results))
    return len(results)


def main(kind):
    global PUBLIC,VALID
    torch.set_num_threads(1)
    select()
    pin = dict(verify(),kind=kind,evaluator=sha(Path(__file__)),weights=[sha(RUN/f"{kind}{s}/end.pt") for s in range(2)])
    VALID = dict(validation(kind))
    for part in ("valid","public"):
        if part=="valid":
            rows = [dict(case=k) for k in VALID]
        else:
            PUBLIC = torch.load(TASKS/"public/tasks.pt",weights_only=True,map_location="cpu")
            with (TASKS/"cases.csv").open() as f:
                rows = [r for r in csv.DictReader(f) if r["kind"]==
                         dict(heat="heat",power="elec",function="paired")[kind]]
            assert len(rows)==dict(heat=192,power=128,function=640)[kind]
        dest = Path("assessment")/(kind+"_"+part)
        dest.mkdir(parents=True,exist_ok=True)
        jobs = [(dest/f"batch{i:04d}",rows[i:i+12],dict(pin,partition=part)) for i in range(0,len(rows),12)]
        with ProcessPoolExecutor(8) as pool:
            n = sum(pool.map(evaluate,jobs))
        assert n==len(rows)*2
        save(dest/"complete.json",dict(pin=pin,rows=n,files={f.name:sha(f) for f in dest.glob("batch*")}))
        print(kind,part,n,flush=True)


if __name__=="__main__":
    for name in sys.argv[1:]:
        main(name)

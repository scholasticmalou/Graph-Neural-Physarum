"""Generate both predictions inside the frozen actor, before material is executed."""
from multiprocessing import get_context
from time import perf_counter
from pathlib import Path
from collections import Counter
import numpy as np
import torch

from extract_binding import (OUT, P, a, c, setup, digest, e, preview, track_gga_calls,
                             validate, write_result)
from assess import load, u, params


@torch.no_grad()
def one(job):
    i,task,sd = job
    m = models[sd]
    old,g,x0,x,_ = c.inputs(i)[task]
    co,top = a.ADAPTER.coordinates(g),a.prepare_topology(g)
    hist = 5 if old is not None else 0
    before = []
    costs = []
    calls = 0

    def inspect(obs,current,proposal,action,slots):
        nonlocal calls
        calls += 1
        if calls<=hist:
            return
        H,Q,_ = obs.service_state
        trial = a.propose(current,action,co)
        tic = perf_counter()
        delta = preview(g,top,co,current,trial,Q)
        costs.append(perf_counter()-tic)
        forecast = (H+delta).amin(1)-g.effective_h_min()
        before.append((current.clone(),trial,forecast.masked_fill(~top.free,torch.inf)))

    m.observer = inspect
    try:
        with track_gga_calls() as counts:
            states = u.t.steps(m,"path",old,g,x0,x)[0]
    finally:
        m.observer = None
    assert calls==counts.nominal_calls==hist+15 and counts.n1_calls==0
    assert counts.other_calls==(hist+15)*int(m.bind_graph(g,top).reads_load_probe)
    pred_x,pred_y,forecast = [torch.stack(v) for v in zip(*before,strict=True)]
    assert torch.equal(pred_y,torch.stack(states[1:]))
    assert params(m)==frozen[sd]
    # No archived moves or ground-truth traces have been opened above.
    prior = e.read(P/"eval"/f"{i}.json")
    rec, = [r for r in prior["rows"] if (r["arm"],r["task"],r["seed"])==("sec",task,sd)]
    with np.load(P/"eval"/rec["file"]) as orig:
        assert np.array_equal(pred_x.numpy(),orig["x"]) and np.array_equal(pred_y.numpy(),orig["actual"])
        mask = orig["target"]
        truth = np.where(mask,orig["actual_room"],np.inf)
        current = np.concatenate([np.where(mask,orig["start_room"],np.inf)[None],truth[:-1]])
        outcome = truth.min(-1)
    pred = forecast.numpy()
    minimum = pred.min(-1)
    with np.load(OUT/"replay"/f"{i}_{task}_{sd}.npz") as ref:
        err = float(abs(ref["post"]-minimum).max())
        assert err<1.e-8 and np.array_equal(ref["post"]<-1.e-4,minimum<-1.e-4)
    active = current.min(-1)>=-1.e-4
    missed = active & ((outcome<-1.e-4)!=(minimum<-1.e-4))
    details=[]
    for t,j in zip(*np.where(missed)):
        details.append(dict(task=task,panel=i,seed=sd,offset=int(j),step=int(t+1),
                       key=prior["keys"][j],head=prior["head"],predicted=float(minimum[t,j]),
                       true=float(outcome[t,j]),pred_user=int(pred[t,j].argmin()),
                       true_user=int(truth[t,j].argmin()),start=float(current[t,j].min())))
    return task,err,counts.to_dict(),details,int(active.sum()),sum(costs)


if __name__=="__main__":
    setup()
    stamp = validate()
    assert stamp==e.read(OUT/"replayed.json")["hashes"]
    models={sd:load("sec"+str(sd),P) for sd in (0,1)}
    frozen={k:params(v) for k,v in models.items()}
    jobs=[(int(i),task,int(sd)) for f in (OUT/"replay").glob("*.npz")
          for i,task,sd in [f.stem.split("_")]]
    assert len(jobs)==300
    results = []
    with get_context("fork").Pool(8) as pool:
        for j,row in enumerate(pool.imap_unordered(one,sorted(jobs)),1):
            results.append(row)
            if j%30==0:
                print("CHECK",j,flush=True)
    total=Counter()
    for r in results:
        total.update(r[2])
    assert total["nominal_calls"]==5500 and total["other_calls"]==2750
    verification = dict(files=stamp,code=digest(Path(__file__)),
         states=frozen,calls=dict(total),trajectories=2400,moves=36000,seconds=sum(r[5] for r in results),
         max_difference=max(r[1] for r in results),eligible=sum(r[4] for r in results),
         errors=[v for r in results for v in r[3]])
    assert verification["eligible"]==33096
    write_result(OUT/"causal.json",verification)
    print("VERIFIED",len(verification["errors"]),verification["max_difference"])

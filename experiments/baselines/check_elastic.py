"""Offline U16-B verification; read only the design files and the public U15 task package."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import numpy as np
import torch

from experiments.baselines.external_admission import TASKS, load_sample, select
from src.determinism import sha256_file as sha

BASE = Path("sq_all")
TASK_DATA = None


def initialize():
    global TASK_DATA
    torch.set_num_threads(1)
    TASK_DATA = torch.load(TASKS/"public/tasks.pt",map_location="cpu",weights_only=True)


@torch.no_grad()
def verify(path):
    part = json.loads(path.read_bytes())
    rawfile = path.with_suffix(".npz")
    assert sha(rawfile)==part["raw"]
    totals = dict(cases=0,states=0,max_error=0.,max_budget=0.,max_residual=0.,max_cleanup=0.,
                  no_slack_predicted=0,violated_after=0,event_steps=0)
    with np.load(rawfile) as a:
        for rec in part["records"]:
            ds,task = load_sample(TASK_DATA,rec)
            prefix = rec["case"]+"/"
            x,j,ok,win,take = [a[prefix+k] for k in ("x","cost","ok","win","take")]
            assert np.array_equal(ds.initial[0].numpy(),x[0])
            assert take[0] and len(x)==rec["n"]
            totals["cases"] += 1
            totals["states"] += len(x)
            for col in ("residual","cleanup"):
                totals["max_"+col] = max(totals["max_"+col],float(a[prefix+col].max()))
            last = 0
            for t,mat in enumerate(x):
                y = torch.from_numpy(mat)[None]
                ds.chart.require_feasible(y)
                obs = ds.observe(y,reference=False)
                if not t:
                    initial = obs
                c,m,s = task.score(obs,initial)
                assert bool(s)==win[t] and bool(m>=0)==ok[t]
                obj = obs.equilibrium.service
                debt = float((-obj.margin(obs.equilibrium.state,True)).relu().sum())
                if t:
                    assert bool(take[t])==(bool(a[prefix+"solved"][t-1]) and
                                           (debt,float(c))<(last_debt,j[last]))
                    if rec["task"]=="M-event":
                        totals["event_steps"] += 1
                        if a[prefix+"slack"][t-1]<=1.e-7:
                            totals["no_slack_predicted"] += 1
                            totals["violated_after"] += int(not ok[t])
                if take[t]:
                    last,last_debt = t,debt
                totals["max_error"] = max(totals["max_error"],abs(j[t]-float(c)))
                totals["max_budget"] = max(totals["max_budget"],float(abs(y.sum()-1)))
            assert last==rec["scores"]["full"]["last"]["at"]
    return totals


if __name__=="__main__":
    select()
    seal = json.loads((BASE/"complete.json").read_bytes())
    for f,h in seal["files"].items():
        assert sha(BASE/f)==h
    with ProcessPoolExecutor(10,initializer=initialize) as pool:
        pieces = list(pool.map(verify,sorted(BASE.glob("part*.json"))))
    result = {key:(max if key.startswith("max") else sum)(r[key] for r in pieces) for key in pieces[0]}
    assert result["cases"]==1223 and result["states"]==22928 and result["max_error"]<1.e-8
    result.update(code=sha(Path(__file__)),seal=sha(BASE/"complete.json"))
    Path("sq_verified.json").write_text(json.dumps(result,indent=2))
    print(result)

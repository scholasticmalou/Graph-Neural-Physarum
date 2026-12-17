"""Compare one-step student proposals along M states to autonomous student trajectories."""
from pathlib import Path
import json
import sys

import torch

from evaluate_pressure_alignment import e
from train_shared_replay import ROOT,teacher


@torch.no_grad()
def run(idx):
    torch.set_num_threads(1)
    e.a.enable_strict_determinism(0)
    split,h,j=e.JOBS[idx]
    tasks=e.inputs(split,h,j,True)
    prior=e.read(Path(f"eval/{idx}.json"))["outputs"]
    closed=e.read(ROOT/f"test/{idx}.json")
    rows=[]
    for s in (0,1):
        guide=teacher(s,"tight")
        student=teacher(s,"nominal")
        student.load_state_dict(torch.load(ROOT/f"out/shared{s}/e12.pt",weights_only=True))
        for task,(old,g,x0,x,_) in tasks.items():
            c=e.a.ADAPTER.coordinates(g)
            top=e.a.prepare_topology(g)
            teachers=guide.bind_graph(g,top)
            policy=student.bind_graph(g,top)
            ht=e.a.prefix(guide,old,x0,x,c,top)
            hs=e.a.prefix(student,old,x0,x,c,top)
            start=x
            for step in range(1,16):
                obs=e.a.fields(g,c,top,x)
                u,ht=teachers(obs,top,ht,c,x,start)
                v,hs=policy(obs,top,hs,c,x,start)
                y=e.a.propose(x,u,c)
                candidate=e.a.propose(x,v,c)
                error=e.a.tv(y,candidate)
                deficit,_=e.score(g,c,candidate)
                for i,depth in enumerate(deficit.amax(1)):
                    z=closed[task][str(s)][i]["path"][step]
                    if step==1:
                        assert abs(float(depth)-z)<1e-7
                    rows.append(dict(step=step,seed=s,i=i,task=task,error=float(error[i]),
                        forced=float(depth),closed=z,teacher=prior[task][f"margin{s}"][i]["path"][step]))
                x=y
            for i,r in enumerate(prior[task][f"margin{s}"]):
                torch.testing.assert_close(x[i],torch.tensor(r["final"],dtype=torch.double),atol=1e-10,rtol=1e-9)
    (ROOT/f"forced/{idx}.json").write_text(json.dumps(rows,allow_nan=False))
    print("verified",idx)


if __name__=="__main__":
    run(int(sys.argv[1]))

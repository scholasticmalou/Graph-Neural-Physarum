"""Read-only continuation regret on the registered wide-demand trajectories."""
import json
import math
from pathlib import Path
from statistics import fmean,median
import sys

import torch
import evaluate_competition as e
from src.hanoi_hydraulics import solve_hazen_williams


def risks(g,c,x):
    H=solve_hazen_williams(c.to_native(x),g)["H"].amin(1)
    margin=(H-g.effective_h_min()).masked_fill(~g.node_mask|g.effective_res_mask(),torch.inf)
    return margin.amin(1)


@torch.no_grad()
def run(idx):
    e.a.enable_strict_determinism(0)
    torch.set_num_threads(1)
    stored=e.read(Path(f"eval/{idx}.json"))
    assert stored["independent"] and "wide" in stored["outputs"]
    models=e.lock()
    assert e.fingerprint(models)==stored["weights"]
    old,g,x0,x,_=e.inputs(stored["split"],stored["head"],stored["j"],True)["wide"]
    c=e.a.ADAPTER.coordinates(g)
    result=[]
    for s in (0,1):
        model=models[f"path{s}"]
        path,_,scores=e.train.steps(model,"path",old,g,x0,x,need_loss=True)
        score=torch.stack(scores)
        diss=torch.stack([e.score(g,c,y)[1] for y in path])
        margin=torch.stack([risks(g,c,y) for y in path])
        for j,orig in enumerate(stored["outputs"]["wide"][f"path{s}"]):
            t=orig["first_service"]
            actual=(-margin[:,j]).relu()
            torch.testing.assert_close(actual,torch.tensor(orig["path"],dtype=torch.double),rtol=1e-8,atol=1e-8)
            assert math.isclose(float(score[-1,j]),orig["obj"],rel_tol=1e-8)
            row=dict(seed=s,i=j+stored["j"],head=stored["head"],split=stored["split"],t=t,
                     relost=orig["relost"],ok=orig["ok"],last=float(margin[-1,j]))
            result.append(row)
            if t is None:
                continue
            row.update(first_margin=float(margin[t,j]),delta_loss=float((score[t+1:,j]/score[t,j]).log().sum()/15),
                       end_log=float((score[-1,j]/score[t,j]).log()),
                       end_diss_log=float((diss[-1,j]/diss[t,j]).log()),
                       move_after=sum(orig["moves"][t:]))
            loss=(margin[t:,j]<-e.TOL).nonzero().flatten()
            if len(loss):
                u=t+int(loss[0])
                row.update(crossing=u,pre=float(margin[u-1,j]),post=float(margin[u,j]),
                           cost_log=float((score[u,j]/score[u-1,j]).log()),
                           diss_log=float((diss[u,j]/diss[u-1,j]).log()))
                sample=g.slice(torch.full((3,),j,dtype=torch.long))
                step=x.new_tensor([.125,.25,.5])[:,None]
                trial=path[u-1][j]+step*(path[u][j]-path[u-1][j])
                row["shrink"]=risks(sample,e.a.ADAPTER.coordinates(sample),trial).tolist()
    Path(f"audit/{idx}.json").write_text(json.dumps(result,allow_nan=False))
    print("verified",idx)


def summary():
    rows=sum([e.read(Path(f"audit/{i}.json")) for i in range(10)],[])
    assert len(rows)==len({(r["seed"],r["split"],r["head"],r["i"]) for r in rows})==160
    out={}
    for name,subset in (("relost",[r for r in rows if r["relost"]]),
                        ("served",[r for r in rows if r["ok"]]),
                        ("ever",[r for r in rows if r["t"] is not None])):
        crossed=[r for r in subset if "crossing" in r]
        out[name]=dict(n=len(subset),crossed=len(crossed),
            hold_better=sum(r["delta_loss"]>1e-10 for r in subset),
            continue_better=sum(r["delta_loss"]< -1e-10 for r in subset),
            median_delta_loss=median(r["delta_loss"] for r in subset),
            first_margin=median(r["first_margin"] for r in subset),
            last=median(r["last"] for r in subset),
            end_score_better=sum(r["end_log"]<0 for r in subset),
            end_diss_pct=100*math.expm1(fmean(r["end_diss_log"] for r in subset)),
            crossing_diss_down=sum(r["diss_log"]<0 for r in crossed),
            crossing_cost_down=sum(r["cost_log"]<0 for r in crossed),
            kept=[sum(r["shrink"][q]>=-e.TOL for r in crossed) for q in range(3)])
    print(out)
    Path("GENFP_COMPETITION_SERVICE_AUDIT_2026-12-12.json").write_text(
        json.dumps(dict(groups=out,rows=rows),allow_nan=False,indent=2))


if __name__=="__main__":
    if sys.argv[1]=="summary":
        summary()
    else:
        run(int(sys.argv[1]))

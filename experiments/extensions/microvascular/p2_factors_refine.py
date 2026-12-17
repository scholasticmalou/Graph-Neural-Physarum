"""FP64 balance refinement for the matched control, before the unchanged mass check."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from p2_factors import OUT,ops,read,save,sha,TOL,SEEDS,ARMS
from p2_factors_fit import stamp,execute,check_run,label

BOUND=1.e-8


def refine(orig,graph,d,mask):
    # The SPD problem and input remain unchanged. One diagonal Richardson sweep
    # targets roundoff in free-node residuals, not a new material action.
    live=orig["mass_residual"]>=BOUND
    assert torch.isfinite(orig["P"]).all() and orig["mass_residual"].max()<100*BOUND
    if not live.any():
        return orig,0
    u,v=graph.edge_index.masked_fill(~graph.edge_mask[:,None],0).unbind(1)
    conduct=orig["G"]
    free=graph.node_mask & ~graph.fixed_mask
    zero=torch.zeros_like(orig["P"])
    def net(flow):
        return zero.scatter_add(1,u,flow).scatter_add(1,v,-flow)
    degree=zero.scatter_add(1,u,conduct).scatter_add(1,v,conduct)
    assert (degree[free]>0.).all()
    degree=degree.masked_fill(~free,1.)
    p=orig["P"]
    q=orig["Q"]
    for sweep in range(1,9):
        r=(graph.node_inflow-net(q)).masked_fill(~free,0.)
        active=(r.abs().amax(1)>=BOUND) & live
        p=p+(.5*r/degree).masked_fill(~active[:,None],0.)
        dp=(p.gather(1,u)-p.gather(1,v)).masked_fill(~graph.edge_mask,0.)
        q=conduct*dp
        res=(net(q)-graph.node_inflow).masked_fill(~free,0.).abs().amax(1)
        if (res<BOUND).all():
            break
    assert (res<BOUND).all(),(orig["mass_residual"].tolist(),res.tolist())
    assert torch.equal(p[graph.fixed_mask],orig["P"][graph.fixed_mask])
    assert torch.equal(q[~live],orig["Q"][~live])
    if mask is not None:
        d=torch.where(mask&graph.edge_mask,(d*.05).clamp_min(1.5),d)
    shear=ops.physics.SHEAR_UNIT_FACTOR*d*dp.abs()/graph.lengths.clamp_min(1.e-9)
    short=(graph.q_min_capillary-q.abs()).relu().masked_fill(~(graph.edge_mask&graph.capillary_mask),0.)
    maxima=short.amax(1)
    now=dict(orig,P=p,Q=q,dP=dp,dissipation=(q*dp).sum(1),mass_residual=res,
             shear_dyn_cm2=shear.masked_fill(~graph.edge_mask,0.),cap_deficit=short,
             max_cap_deficit=maxima,cap_feasible=maxima<=TOL)
    assert torch.equal(orig["cap_feasible"],now["cap_feasible"])
    assert (orig["Q"]-q).abs().max()<1.e-6
    assert (now["dissipation"]/orig["dissipation"]-1).abs().max()<1.e-7
    return now,sweep


@contextmanager
def guard(first):
    records=[]
    native=ops.physics.solve_microvascular_flow
    idx=0
    def equilibrium(d,g,**kw):
        nonlocal idx
        step,t=divmod(idx,16)
        idx+=1
        result=native(d,g,**kw)
        if not (result["mass_residual"]>=BOUND).any():
            return result
        fixed,n=refine(result,g,d,kw.get("occluded_edge_mask"))
        assert fixed["Q"].requires_grad==result["Q"].requires_grad
        for j in (result["mass_residual"]>=BOUND).nonzero().flatten():
            one=dict(step=first+step,t=t,index=int(j),sweeps=n,
                 residual=result["mass_residual"][j].item(),after=fixed["mass_residual"][j].item(),
                 field=(result["Q"][j]-fixed["Q"][j]).abs().max().item(),
                 energy=(fixed["dissipation"][j]/result["dissipation"][j]-1).item())
            print("REFINED",one,flush=True)
            records.append(one)
            save(OUT/"refinement_log.json",records)
        return fixed
    with patch.object(ops.physics,"solve_microvascular_flow",equilibrium):
        yield records


def complete():
    torch.set_num_threads(1)
    proof=read(OUT/"environment_probe.json")
    assert proof["audits"]==read(OUT/"audit_files.json")
    assert read(OUT/"prefix.json")["full_check"]==sha(OUT/"environment_probe.json")
    path=OUT/"o_sq1"
    assertion=OUT/"refinement_input.json"
    if not assertion.exists():
        prior=read(path/"history.json")
        assert len(prior)==104
        save(assertion,dict(prefix=sha(path/"progress.pt"),history=sha(path/"history.json"),
                  completed=len(prior),code=sha(Path(__file__)),source=stamp()))
    current=len(read(path/"history.json"))
    assert read(assertion)["source"]==stamp()
    with guard(current) as fixes:
        execute(("o","sq",1,192))
    if current==104:
        assert fixes and fixes[0]["step"]==109 and fixes[0]["t"]==15 and fixes[0]["index"]==7
    runs={label("o",a,s):check_run(stamp(),"o",a,s)[0] for a in ARMS for s in SEEDS}
    save(OUT/"matched.json",dict(stamp=stamp(),runs=runs,precision=sha(Path(__file__)),
        corrected=sha(OUT/"refinement_log.json"),receipt=sha(assertion)))
    save(OUT/"environment.json",dict(audits=proof["audits"],probe=sha(OUT/"environment_probe.json"),
         prefix=sha(OUT/"prefix.json"),baseline=sha(OUT/"matched.json")))
    print("MATCHED",sha(OUT/"matched.json"),flush=True)


if __name__=="__main__":
    complete()

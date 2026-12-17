"""Read-only verification of U16-C CDU on synthetic validation only."""
import json
from pathlib import Path
import torch

from experiments.baselines.eval_external import fitted, prep, EXTRA, DesignGraph, sha
from experiments.extensions.microvascular.microvascular_physics import solve_microvascular_flow


def check(ds,task,net):
    graph = DesignGraph(ds,task)
    lam = graph.random_multiplier()
    with torch.no_grad():
        trace = net(graph,lam)
    out = []
    for layer,(z,w,r) in enumerate(trace):
        shares = graph.shares(z)
        raw = solve_microvascular_flow(ds.chart.to_native(shares),ds.batch,
                                      occluded_edge_mask=ds.occlusion)
        reference = solve_microvascular_flow(ds.chart.to_native(ds.initial),ds.batch,
                                            occluded_edge_mask=ds.occlusion)
        energy = (raw["dissipation"]/reference["dissipation"]).log()
        target = ds.batch.q_min_capillary
        excess = (target-raw["Q"].abs())/target.clamp_min(.1)
        signed = torch.where(ds.batch.capillary_mask,excess,0.)
        torch.testing.assert_close(energy,r.cost,atol=1.e-10,rtol=1.e-10)
        torch.testing.assert_close(signed,r.violation[:,graph.n:],atol=1.e-10,rtol=1.e-10)
        assert not w.masked_select(~graph.constraint).any()
        visible = w[graph.constraint]
        m = dict(layer=layer,multiplier=float(visible.mean()),active=int((visible>0).sum()),
                 objects=len(visible),power=float(energy.exp()),term=float((r.violation*w).sum()),
                 sat=float((z[graph.edges].abs()>2.99).double().mean()),
                 safe=bool(raw["cap_feasible"][0]),gap=float(raw["max_cap_deficit"][0]))
        if layer in (0,6):
            # Local derivatives at the common input, not backprop through a policy.
            origin = torch.zeros_like(z,requires_grad=True)
            state = graph.measure(origin)
            dcost, = torch.autograd.grad(state.cost.sum(),origin,retain_graph=True)
            dservice, = torch.autograd.grad((state.violation*w).sum(),origin)
            mask = graph.edges
            a,b = dcost[mask],dservice[mask]
            combined = a+b
            m.update(ratio=float(b.norm()/a.norm().clamp_min(1.e-12)),
                     cos=float(a@b/(a.norm()*b.norm()).clamp_min(1.e-12)),
                     conflict=bool(combined@a<0.),move_uphill=bool(a@z[mask]>0.))
        out.append(m)
    zero = torch.zeros_like(lam)
    with torch.no_grad():
        y = net.propose(graph,zero)[-1]
        score = graph.measure(y)
    return dict(layers=out,free_power=float(score.cost.exp()),free_tv=float(.5*(graph.shares(y)-ds.initial).abs().sum()))


if __name__=="__main__":
    torch.set_num_threads(1)
    rows = []
    for i,meta in enumerate(prep("micro","val")):
        name = meta["case"]
        ds,task = EXTRA[name]
        for seed in (0,1):
            model = fitted("micro",seed)
            torch.manual_seed(161660000+100000*seed+i)
            rows.append(dict(case=name,seed=seed,**check(ds,task,model)))
    assert len(rows)==128
    report = dict(code=sha(Path(__file__)),rows=rows)
    Path("cdu_check.json").write_text(json.dumps(report,allow_nan=False))
    print("Verified",len(rows)*7,"validation decisions")

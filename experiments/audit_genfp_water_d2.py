"""Check D2 with literal diameter damage rather than equivalent hydraulic lengths."""

from dataclasses import replace
import json

import torch

from genfp_water_d2 import ADAPTER, ROOT, RATIO, TOL, CAP, damaged, load_graphs, tv
from run_genfp_water_d2 import LockedAdapter, fields, material_refresh
from run_neural_physarum_v2 import _write_json
from src.determinism import enable_strict_determinism
from src.hanoi_hydraulics import compute_hanoi_objective
from src.physical_observables import prepare_topology
from train_genfp_water_w1_dual import archived_model


def direct(x, chart, fixed, emergency):
    d = chart.to_native(x)
    return compute_hanoi_objective(torch.where(fixed,d*RATIO,d), emergency,lambda_fail=0.,
                                   nom_head_weight=ADAPTER.nom_head_weight,smooth_tau=ADAPTER.smooth_tau)


def main():
    torch.set_num_threads(1)
    enable_strict_determinism(12)
    checks = {"events":0,"witnesses":0,"terminals":0,"observable_checks":0,
              "max_witness_tv":0.,"max_gradient_error":0.}
    model = archived_model(ROOT.parent/"archived_w1","probe",0,"cpu",dual=False)
    for key,g in load_graphs().items():
        event=json.loads((ROOT/"events"/f"{key}.json").read_text())
        rows=event["events"]
        x=torch.tensor(event["history"][-1],dtype=torch.float64)[None].expand(len(rows),-1)
        ids=torch.tensor([e["pipe"] for e in rows])
        chart,live,emergency,fixed=damaged(g,x,ids)
        old=direct(x,chart,fixed,emergency)
        checks["events"]+=len(rows)
        for j,e in enumerate(rows):
            assert (float(old["nom_max_deficit"][j])<=TOL)==(e["group"]=="maintain")
        y=x.clone()
        ix=[]
        for j,e in enumerate(rows):
            if e["witness"]:
                ix.append(j)
                y[j]=torch.tensor(e["witness"]["shares"],dtype=x.dtype)
        if ix:
            chart.require_feasible(y)
            assert torch.equal(y[fixed],x[fixed]) and float(tv(x,y).max())<=CAP+1e-12
            assert (direct(y,chart,fixed,emergency)["nom_max_deficit"][ix]<=TOL).all()
            checks["witnesses"]+=len(ix)
            checks["max_witness_tv"]=max(checks["max_witness_tv"],float(tv(x,y).max()))
        if key.endswith("_00"):
            z=x.detach().clone().requires_grad_(True)
            grad,=torch.autograd.grad(direct(z,chart,fixed,emergency)["total"].sum(),z)
            feedback=LockedAdapter(**vars(ADAPTER),chart=chart).evaluate(x,live)
            movable=live.edge_mask & ~fixed
            err=float((feedback.share_benefit+grad)[movable].abs().max()/grad[movable].abs().max())
            assert err<1e-7
            checks["max_gradient_error"]=max(checks["max_gradient_error"],err)
            with torch.no_grad():
                top=prepare_topology(live)
                obs=fields(live,chart,top,x)
                torch.testing.assert_close(material_refresh(obs,x,chart).edge,obs.edge)
                bound=model.bind_graph(live,top)
                action,_=bound(obs,top,None,chart,x,x)
                ctx=model.load_projection(bound.physical_slots(obs,chart,x))
                replay,_=model(obs,top,None,bound.base.weight,None,nominal_node_context=bound.base.node_context,
                               nominal_edge_context=ctx)
                torch.testing.assert_close(action,replay,atol=0,rtol=0)
                checks["observable_checks"]+=1
        output=json.loads((ROOT/"results"/f"{key}.json").read_text())
        for arm in ("unit","keep0","keep1","reset0","reset1","frozen0","frozen1"):
            end=torch.tensor([r[arm]["terminal"] for r in output["rows"]],dtype=x.dtype)
            chart.require_feasible(end)
            assert torch.equal(x[fixed],end[fixed])
            score=direct(end,chart,fixed,emergency)
            for metric in ("nom_obj","nom_diss_kw","nom_max_deficit"):
                saved=torch.tensor([r[arm]["path"][-1][metric] for r in output["rows"]],dtype=x.dtype)
                torch.testing.assert_close(score[metric],saved,atol=1e-6,rtol=1e-7)
                if metric=="nom_max_deficit":
                    assert torch.equal(score[metric]<=TOL,saved<=TOL)
            checks["terminals"]+=len(end)
    _write_json(ROOT/"audit.json",checks)
    print(checks)


if __name__=="__main__":
    main()

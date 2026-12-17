"""Nominal frozen water pressure/recovery screen with independent boundary factors."""

import argparse
from dataclasses import replace
import math
from pathlib import Path
from statistics import fmean, median

import torch

from run_genfp_water_w1_independent import HASHES, check_gradient, read, reference, topology_keys
from run_neural_physarum_v2 import _write_json
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file
from src.genfp_water_load_observation import WaterLoadMean, varying_reservoir_heads
from src.hanoi_hydraulics import (
    HW_BETA, HydraulicConvergenceError, WaterNetworkBatch, generate_synthetic_water_dataset, solve_hazen_williams,
    track_gga_calls,
)
from src.neural_physarum_v2 import uniform_native_shares
from src.physical_observables import prepare_topology
from train_genfp_boundary_heads import SERVICE_TOL_M, STEPS, WaterCase, load_panels
from water_boundary_head_pair import ADAPTER


SIZES = (22,42,80)
ARMS = ("probe","zero","unit")
MARGINS = {"roomy":5., "tight":.2, "need025":-.25, "need100":-1.}
TINY = 1./256
RTOL = 1e-8


def pressure(graph, x=None):
    chart = ADAPTER.coordinates(graph)
    s = uniform_native_shares(chart) if x is None else x
    h = solve_hazen_williams(chart.to_native(s),graph)["H"]
    valid = graph.node_mask & ~graph.effective_res_mask()
    return h.masked_fill(~valid[:,None],torch.inf).amin((1,2))


def geometry(n, *, count=8, seed=None):
    raw = generate_synthetic_water_dataset(count,n,n,num_scenarios=2,seed=92200+n if seed is None else seed,
                                           dtype=torch.float64)
    ok = torch.arange(raw.batch_size)
    r0 = raw.res_idx
    gap = (raw.coords - raw.coords[ok,r0,None]).square().sum(-1)
    r1 = gap.masked_fill(~raw.node_mask | raw.effective_res_mask(),-torch.inf).argmax(-1)
    gap2 = (raw.coords - raw.coords[ok,r1,None]).square().sum(-1)
    two = raw.effective_res_mask().clone()
    two[ok,r1] = True
    r2 = torch.minimum(gap,gap2).masked_fill(~raw.node_mask | two,-torch.inf).argmax(-1)
    three = two.clone()
    three[ok,r2] = True
    target = raw.demands.masked_fill(~raw.node_mask[:,None],0.).sum(-1,keepdim=True)
    d = raw.demands.masked_fill(three[:,None],0.)
    if (d.sum(-1) <= 0.).any():
        raise ValueError("No surviving consumer load")
    d = d * target / d.sum(-1,keepdim=True)
    torch.testing.assert_close(d.sum(-1,keepdim=True),target,rtol=1e-14,atol=1e-14)
    g = replace(raw, demands=d,res_mask=two)
    g = replace(g, non_bridge_mask=prepare_topology(g).admissible_closure)
    eq = replace(g,res_heads_node=g.effective_res_heads())
    p = pressure(eq)
    delta = eq.res_head-p
    if (delta<=0).any():
        raise ValueError("Invalid load scale")
    d = d*((eq.res_head-66.)/delta)[:,None,None].pow(HW_BETA)
    eq = replace(eq,demands=d)
    return eq, three, (r0,r1,r2)


def boundary(eq, three, sources, r_count, span):
    r0,r1,_ = sources
    idx = torch.arange(eq.batch_size)
    m = eq.effective_res_mask() if r_count==2 else three
    heads = torch.where(m,eq.res_head[:,None],0.)
    heads[idx,r0] -= span/2.
    heads[idx,r1] += span/2.
    g = replace(eq,res_mask=m,res_heads_node=heads)
    g = replace(g,non_bridge_mask=prepare_topology(g).admissible_closure)
    torch.testing.assert_close(heads.sum(-1)/m.sum(-1),eq.res_head,rtol=0,atol=1e-12)
    torch.testing.assert_close(eq.demands,g.demands,rtol=0,atol=0)
    return g


def freeze(old, independent, out):
    prior = [*load_panels(old,"cpu")[0].values(), *load_panels(independent,"cpu")[0].values()]
    used = {key for pair in prior for key in topology_keys(pair[0])}
    cases = {}

    def put(group, spec, g, margin):
        if g.h_min_node is not None or g.elevations is not None:
            raise ValueError("Stress screen requires the native synthetic pressure convention")
        cases[group] = {"spec":spec, "graph":vars(g), "hash":batch_fingerprint(g),
                        "topology":list(topology_keys(g)), "initial_margin_m":margin.tolist()}

    for n in SIZES:
        eq, three, sources = geometry(n)
        ids = list(topology_keys(eq))
        if len(ids) != len(set(ids)) or used.intersection(ids):
            raise ValueError("Stress topology overlaps existing evidence")
        used.update(ids)
        anchor = boundary(eq,three,sources,2,30)
        for r in (2,3):
            for width in (30,60):
                minimum = pressure(anchor)-5.
                other = replace(boundary(eq,three,sources,r,width),h_min=minimum)
                margin = pressure(other)-minimum
                put(f"B{n}_{r}_{width}",{"block":"boundary","n":n,"sources":r,"span":width},other,margin)
        if n in (22,42):
            for width in (0,30):
                base = boundary(eq,three,sources,2,width)
                p = pressure(base)
                for tier,m in MARGINS.items():
                    g = replace(base,h_min=p-m)
                    margin = pressure(g)-g.h_min
                    torch.testing.assert_close(margin,g.h_min.new_full(margin.shape,m),atol=1e-9,rtol=0)
                    put(f"P{n}_{width}_{tier}",{"block":"pressure","n":n,"sources":2,"span":width,"tier":tier},g,margin)
    torch.save(cases,out)
    print(f"Frozen {len(cases)} cells and {len(SIZES)*8} graph geometries: {sha256_file(out)}",flush=True)


def pass_service(p):
    return p["nom_max_deficit"] <= SERVICE_TOL_M


def cmp(a,b):
    return (a["total"]-b["total"])/max(abs(b["total"]),1e-12)


def record(path, kinds, lost, attempted, failure=None):
    ok = [pass_service(s) for s in path]
    first = next((i for i,x in enumerate(ok) if x),None)
    final = ok[-1] and failure is None
    return {"path":path,"initial_ok":ok[0],"terminal_ok":final,"recovery":first,
            "relost":lost,"classification":kinds,"feedback_attempts":attempted,"error":failure,
            "rebound_pct":100*max(0.,path[-1]["total"]/min(s["total"] for i,s in enumerate(path) if ok[i])-1.)
            if final else None}


def paths(case, m):
    with track_gga_calls() as calls:
        t = case.trace(m)
    n_empty = STEPS if m.enabled and varying_reservoir_heads(case.graph).any() else 0
    if (calls.nominal_calls,calls.other_calls,calls.n1_calls)!=(STEPS,n_empty,0):
        raise ValueError("Neural rollout violated its solve ledger")
    raw = [case.score(x) for x in t.shares]
    tiny = {}
    for i,(a,b) in enumerate(zip(raw,raw[1:])):
        ok = (a["nom_max_deficit"]<=SERVICE_TOL_M)&(b["nom_max_deficit"]<=SERVICE_TOL_M)
        harm = ok & ((b["total"]-a["total"])>RTOL*a["total"].abs().clamp_min(1e-12))
        ids = harm.nonzero().flatten()
        if ids.numel():
            subcase = WaterCase(case.graph.slice(ids))
            trial = t.shares[i][ids]+TINY*(t.shares[i+1][ids]-t.shares[i][ids])
            subcase.chart.require_feasible(trial,atol=1e-12)
            try:
                val = subcase.score(trial)
                for j,k in enumerate(ids.tolist()):
                    tiny[i,k] = {key:float(val[key][j]) for key in ("total","nom_max_deficit","nom_diss_kw")}
            except HydraulicConvergenceError:
                for j,k in enumerate(ids.tolist()):
                    try:
                        one = WaterCase(subcase.graph.slice(slice(j,j+1)))
                        val = one.score(trial[j:j+1])
                        tiny[i,k] = {key:float(val[key][0]) for key in ("total","nom_max_deficit","nom_diss_kw")}
                    except HydraulicConvergenceError:
                        tiny[i,k] = None
    output = []
    for j in range(case.graph.batch_size):
        p = [{k:float(y[k][j]) for k in ("total","nom_max_deficit","nom_diss_kw")} for y in raw]
        cuts, lost = [], 0
        for i,(a,b) in enumerate(zip(p,p[1:])):
            if pass_service(a) and not pass_service(b):
                lost += 1
            if (i,j) in tiny:
                t = tiny[i,j]
                if t is None:
                    cuts.append({"step":i+1,"kind":"unclear","full":cmp(b,a),"small":None,"tiny_state":None})
                    continue
                rel = cmp(t,a)
                kind = ("overshoot" if rel < -RTOL else "uphill" if rel > RTOL else "unclear") if pass_service(t) else "unclear"
                cuts.append({"step":i+1,"kind":kind,"full":cmp(b,a),"small":rel,"tiny_state":t})
        output.append(record(p,cuts,lost,1+STEPS+n_empty))
    return output


@torch.no_grad()
def model_paths(g,m):
    try:
        return paths(WaterCase(g),m)
    except HydraulicConvergenceError:
        output = []
        for one in (g.slice(slice(i,i+1)) for i in range(g.batch_size)):
            try:
                output += paths(WaterCase(one),m)
            except HydraulicConvergenceError as exc:
                c = WaterCase(one)
                x = uniform_native_shares(c.chart)
                start = c.score(x)
                p = [{k:float(start[k][0]) for k in ("total","nom_max_deficit","nom_diss_kw")}]
                output.append(record(p,[],0,None,str(exc)))
        return output


def unit(g, span):
    d = reference(g,{},int(span>0),False,spend=True)
    p = [s for _,s in d["path"]]
    lost = sum(pass_service(a) and not pass_service(b) for a,b in zip(p,p[1:]))
    row = record(p,[],lost,d["feedback_attempts"])
    row["recovery_gga"] = (d["path"][row["recovery"]][0] if row["recovery"] is not None else None)
    row["gga"] = d["gga"]
    return row


def evaluate(a):
    bank = torch.load(a.panel,map_location="cpu",weights_only=True)
    m = None
    if a.arm != "unit":
        p = a.weights/f"{a.arm}{a.seed}"/"e24.pt"
        if sha256_file(p)!=HASHES[a.arm][a.seed]:
            raise ValueError("Model did not come from the frozen W1 four arms")
        m = WaterLoadMean(enabled=a.arm=="probe").double().eval()
        m.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"),strict=True)
    out = {}
    for key,v in bank.items():
        spec = v["spec"]
        if spec["n"] != a.n:
            continue
        g = WaterNetworkBatch(**v["graph"])
        if batch_fingerprint(g)!=v["hash"]:
            raise ValueError("Sample changed after freezing")
        if m is None:
            error = check_gradient(g.slice(slice(0,1)))
            rows = [unit(g.slice(slice(i,i+1)),spec["span"]) for i in range(g.batch_size)]
        else:
            error = None
            rows = model_paths(g,m)
        for r,gap in zip(rows,v["initial_margin_m"],strict=True):
            known = max(-gap,0.)
            if not math.isclose(r["path"][0]["nom_max_deficit"],known,abs_tol=1e-9,rel_tol=1e-8):
                raise ValueError("Initial pressure differs from the frozen graph")
            r["start_margin_m"] = gap
        out[key] = {"spec":spec,"rows":rows,"topologies":v["topology"],"gradient_error":error}
    _write_json(a.out,{"groups":out,"panel":sha256_file(a.panel),"arm":a.arm,"seed":a.seed,"n":a.n})


def summary(rows):
    good = [r for r in rows if r["initial_ok"]]
    bad = [r for r in rows if not r["initial_ok"]]
    reached = [r for r in rows if r["recovery"] is not None]
    costs = [r["path"][-1]["total"] for r in rows if r["terminal_ok"]]
    rebounds = [r["rebound_pct"] for r in rows if r["rebound_pct"] is not None]
    steps = [k for r in rows for k in r["classification"]]
    return {"n":len(rows),"start_ok":len(good),"start_bad":len(bad),
            "ever_recovered":sum(r["recovery"] is not None for r in bad),
            "finish_recovered":sum(r["terminal_ok"] for r in bad),
            "finish_ok":sum(r["terminal_ok"] for r in rows),
            "relost_groups":sum(r["relost"]>0 for r in reached),"ever_service":len(reached),
            "loss_events":sum(r["relost"] for r in rows),
            "feasible_transitions":sum(pass_service(x) and pass_service(y)
                 for r in rows for x,y in zip(r["path"],r["path"][1:])),
            "diss_increase_while_feasible":sum(pass_service(x) and pass_service(y)
                 and y["nom_diss_kw"]-x["nom_diss_kw"]>RTOL*max(1e-12,abs(x["nom_diss_kw"]))
                 for r in rows for x,y in zip(r["path"],r["path"][1:])),
            "harmful_feasible":len(steps),"overshoot":sum(k["kind"]=="overshoot" for k in steps),
            "small_uphill":sum(k["kind"]=="uphill" for k in steps),
            "unclear":sum(k["kind"]=="unclear" for k in steps),
            "errors":sum(r["error"] is not None for r in rows),
            "mean_cost":fmean(costs) if costs else None,"rebound_med_pct":median(rebounds) if rebounds else None,
            "rebound_over_2pct":sum(r>2. for r in rebounds),
            "median_feedback_attempts":median(r["feedback_attempts"] for r in rows if r["feedback_attempts"] is not None)}


def aggregate(root,out):
    cells = {}
    stamp = None
    for n in SIZES:
        for a in ARMS:
            for seed in ((0,) if a=="unit" else (0,1)):
                doc = read(root/f"{a}{seed}_{n}.json")
                if (doc["arm"],doc["seed"],doc["n"])!=(a,seed,n) or stamp not in (None,doc["panel"]):
                    raise ValueError("Arm or frozen panel identity mismatch")
                stamp = doc["panel"]
                for k,v in doc["groups"].items():
                    c = cells.setdefault(k,{"spec":v["spec"],"topologies":v["topologies"],"methods":{}})
                    if c["spec"] != v["spec"] or c["topologies"] != v["topologies"]:
                        raise ValueError("Pairing differs between stress-screen arms")
                    if v["gradient_error"] is not None:
                        c["gradient_error"] = v["gradient_error"]
                    c["methods"].setdefault(a,[]).extend(v["rows"])
    sums = {}
    for k,c in cells.items():
        raw = c["methods"]
        n = len(c["topologies"])
        if len(raw["unit"])!=n or any(len(raw[a])!=2*n for a in ("zero","probe")):
            raise ValueError("Incomplete paired stress group")
        means = {a:summary(v) for a,v in raw.items()}
        pairs = {}
        for a in ("zero","unit"):
            u = raw[a] if a=="zero" else raw[a]*2
            d = [math.log(x["path"][-1]["total"]/y["path"][-1]["total"])
                 for x,y in zip(raw["probe"],u,strict=True) if x["terminal_ok"] and y["terminal_ok"]]
            pairs[a] = {"common":len(d),"delta_pct":100*math.expm1(fmean(d)) if d else None}
        sums[k] = {"spec":c["spec"],"topologies":c["topologies"],"gradient_error":c["gradient_error"],
                   "arms":means,"probe_vs":pairs}
    _write_json(out,{"cells":sums,"panel":stamp})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","eval","aggregate"))
    p.add_argument("--old",type=Path)
    p.add_argument("--independent",type=Path)
    p.add_argument("--panel",type=Path)
    p.add_argument("--weights",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--root",type=Path)
    p.add_argument("--n",type=int,choices=SIZES)
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--seed",type=int,choices=(0,1),default=0)
    a = p.parse_args()
    torch.set_num_threads(1)
    enable_strict_determinism(11)
    if a.mode=="freeze":
        freeze(a.old,a.independent,a.out)
    elif a.mode=="eval":
        evaluate(a)
    else:
        aggregate(a.root,a.out)

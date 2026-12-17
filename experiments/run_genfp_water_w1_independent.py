"""Freeze new head pairs, evaluate W1 without training, and rate exact-gradient references."""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median
import time

import numpy as np
import torch

from benchmark_np_water_anchors import water_score
from run_neural_physarum_v2 import _chunks, _write_json
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file
from src.genfp_factorized import ConstantGlobalScalePolicy
from src.genfp_rollout import run_genfp
from src.genfp_water_load_observation import WaterLoadMean
from src.hanoi_hydraulics import track_gga_calls
from src.material_update import material_mirror_step
from src.neural_physarum_v2 import uniform_native_shares
from summarize_genfp_boundary_heads import compare, directions, terminal
from train_genfp_boundary_exposure import PANEL_HASH
from train_genfp_boundary_heads import SERVICE_TOL_M, STEPS, assess, load_panels
from water_boundary_head_pair import ADAPTER, choose_witnesses, paired_panel


SPECS = {"id": ((72,18,26,71276),12), "ood": ((96,38,46,81276),8)}
PRIOR_OUTSIDE = ((72,18,26,51276), (96,38,46,61276))
HASHES = {"probe": ("f595e978a447fa9c2121f1f7628435798252382036c0ab3b093f59fb3d907357",
                    "8edb25354aa517ee93012c6e2445c101b6cb2984ee75389e78de7bf1e4d602d1"),
          "zero": ("93c3a34e14254e8fbdee1a7b0b24b35ec88959af4df28ace8e53c93765634f7d",
                   "05c3f74f04c301c2bc7382654b07e4ac7c03766cc32601d88b49ab6680a490c9")}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def topology_keys(g):
    for i in range(g.batch_size):
        dig = hashlib.sha256()
        for x in (g.coords[i,g.node_mask[i]], g.edge_index[i,:,g.edge_mask[i]], g.lengths[i,g.edge_mask[i]]):
            dig.update(x.contiguous().numpy().tobytes())
        yield dig.hexdigest()


def freeze(prior, out):
    if sha256_file(prior) != PANEL_HASH:
        raise ValueError("Expected original W1 panel")
    ds, _, _, toy = load_panels(prior, "cpu")
    used = {x for a,_ in ds.values() for x in topology_keys(a)}
    for spec in PRIOR_OUTSIDE:
        eq, _ = paired_panel(spec)
        used.update(topology_keys(eq))
    data = {"splits": {}, "witnesses": {}, "candidate_counts": {}, "toy": toy}
    for split, (spec, take) in SPECS.items():
        a,b = paired_panel(spec)
        ids = list(topology_keys(a))
        if used.intersection(ids) or len(set(ids)) != len(ids):
            raise ValueError("Independent pool contains a repeated topology")
        used.update(ids)
        w = choose_witnesses(a,b)
        yes = [i for i,x in enumerate(w) if x["valid"]]
        no = [i for i,x in enumerate(w) if not x["valid"]]
        if min(len(yes),len(no)) < take:
            raise ValueError("Insufficient predeclared physical witness strata")
        i = sorted(yes[:take]+no[:take])
        src = [a.slice(torch.tensor(i)), b.slice(torch.tensor(i))]
        data["splits"][split] = {"eq":vars(src[0]), "alt":vars(src[1]),
                                  "digests":[batch_fingerprint(s) for s in src]}
        data["witnesses"][split] = [w[j] for j in i]
        data["candidate_counts"][split] = {"pool":len(w), "verified_flips":len(yes), "selected":i,
                                            "seed":spec[-1], "topologies":[ids[j] for j in i]}
    torch.save(data, out)
    print("Frozen independent panel", data["candidate_counts"], sha256_file(out), flush=True)


def score(feedback):
    return {k: feedback.scores[k].item() for k in ("total","nom_max_deficit","nom_diss_kw")}


class AcceptedLedger:
    def __init__(self, feedback_cap=None):
        self.trial, self.attempts = 0, 0
        self.results = {}
        self.feedback_cap = feedback_cap

    def coordinates(self, graph):
        return ADAPTER.coordinates(graph)

    def candidate(self, *args, **kwargs):
        self.trial += 1
        suggestion = material_mirror_step(*args, **kwargs)
        if self.feedback_cap is not None and self.attempts >= self.feedback_cap:
            return replace(suggestion, shares=args[1])
        return suggestion

    def evaluate_for_update(self, x, g, *, material_atol):
        if self.feedback_cap is not None and self.attempts >= self.feedback_cap:
            raise ValueError("Unexpected attempt beyond the agreed GGA cap")
        self.attempts += 1
        f = ADAPTER.evaluate_for_update(x,g,material_atol=material_atol)
        self.results[self.trial] = (self.attempts, score(f))
        return f


@torch.no_grad()
def reference(g, w, h, fixed, spend=False):
    chart = ADAPTER.coordinates(g)
    x = uniform_native_shares(chart)
    cap = 1+STEPS*(1+h)
    ledger = AcceptedLedger(cap if spend else None)
    response = ConstantGlobalScalePolicy(.75).bind_rollout() if fixed else None
    start = time.perf_counter()
    with track_gga_calls() as calls:
        result = run_genfp(ledger,g,x,steps=cap-1 if spend else STEPS,response_policy=response,
                           service_tol_m=SERVICE_TOL_M,candidate_solver=ledger.candidate)
    elapsed = time.perf_counter()-start
    if (calls.n1_calls or calls.other_calls or calls.nominal_calls != len(ledger.results)
            or ledger.attempts < calls.nominal_calls):
        raise ValueError("Nominal feedback and hydraulic trial ledger differ")
    path, attempt = [ledger.results[0]],0
    for step in result.trace:
        attempt += step.trials
        if step.status == "accepted":
            path.append(ledger.results[attempt])
    if attempt != ledger.trial or path[-1][1] != score(result.last.feedback):
        raise ValueError("Matched-budget replay selected a different accepted terminal")
    if any(q[1]["total"] >= p[1]["total"] for p,q in zip(path,path[1:])):
        raise ValueError("Analytic acceptance lost descent")
    capped = [x for x in path if x[0] <= cap][-1]
    return {"witness":w, "head":h, "last":path[-1][1], "at_w1_gga_cap":capped[1], "cap":cap,
            "best":score(result.best_service.feedback) if result.best_service else None,
            "first":path[0][1], "path":path, "trials":[asdict(s) for s in result.trace],
            "gga":calls.to_dict(), "feedback_attempts":ledger.attempts,"seconds":elapsed}


def check_gradient(graph):
    chart = ADAPTER.coordinates(graph)
    x = uniform_native_shares(chart)
    analytic = ADAPTER.evaluate_for_update(x,graph)
    live = x.detach().requires_grad_()
    total = water_score(live,chart,graph,ADAPTER)["total"]
    (grad,) = torch.autograd.grad(total.sum(),live)
    torch.testing.assert_close(total,analytic.objective, atol=1e-8, rtol=1e-8)
    m = graph.edge_mask
    error = ((grad+analytic.share_benefit)[m].abs().max()/grad[m].abs().max().clamp_min(1e-30)).item()
    if error > 1e-7:
        raise ValueError(f"Analytic total-objective gradient disagrees with autograd: {error:g}")
    return error


def analytic(args):
    ds, ws, _, _ = load_panels(args.panel,"cpu")
    out, errors = {}, []
    for h, g in enumerate(ds[args.split]):
        errors.append(check_gradient(g.slice(slice(0,1))))
        for i, (one,w) in enumerate(zip(_chunks(g,1),ws[args.split],strict=True)):
            for name in ("unit","fixed"):
                val = reference(one,w,h,name=="fixed",spend=args.spend_w1_budget)
                out.setdefault(name,[[],[]])[h].append(val)
    _write_json(args.out, {"split":args.split,"rows":out,"gradient_max_relative_by_head":errors,
                          "panel_sha256":sha256_file(args.panel)})


@torch.no_grad()
def frozen(args):
    ds, ws, _, _ = load_panels(args.panel,"cpu")
    folder = args.weights/f"{args.arm}{args.seed}"
    path = folder/"e24.pt"
    manifest = read(folder/"w1.json")
    original = read(folder/"run.json")
    if (sha256_file(path) != HASHES[args.arm][args.seed]
            or sha256_file(folder/"run.json") != manifest["run_sha256"]
            or original["checkpoints"]["24"]["sha256"] != HASHES[args.arm][args.seed]):
        raise ValueError("Expected a frozen W1 checkpoint and run manifest")
    if sha256_file(args.panel) == PANEL_HASH:
        panels = original["checkpoints"]["24"]["evals"]
    else:
        m = WaterLoadMean(enabled=args.arm=="probe").double().eval()
        m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        panels = {k: assess(m,*ds[k],ws[k]) for k in SPECS}
    _write_json(args.out, {"weight_sha256":sha256_file(path),"panel_sha256":sha256_file(args.panel),
                          "seed":args.seed,"arm":args.arm,"panels":panels})


def effect(rows, refs, h, key):
    table, by_graph = [],{}
    for k,r in enumerate(rows):
        f = refs[k % len(refs)]
        if r["witness"] != f["witness"]:
            raise ValueError("Neural and analytic topology order differ")
        initial = r["paths"][h][0]
        if not all(math.isclose(initial[k],f["first"][k],abs_tol=1e-8,rel_tol=1e-9)
                   for k in ("total","nom_max_deficit","nom_diss_kw")):
            raise ValueError("Different material or initial scoring between arms")
        p, a = r["paths"][h][-1], f[key]
        if a is None or max(p["nom_max_deficit"],a["nom_max_deficit"]) > SERVICE_TOL_M:
            continue
        x = math.log(p["total"]/a["total"])
        table.append(x)
        by_graph.setdefault(f["witness"]["graph"],[]).append(x)
    if not table:
        return {"common":0}
    g = np.array([np.mean(v) for v in by_graph.values()])
    rng = np.random.default_rng(77791)
    boot = g[rng.integers(len(g),size=(10000,len(g)))].mean(-1)
    return {"common":len(table),"delta_pct":100*math.expm1(fmean(table)), "topology_wins":int((g<0).sum()),
            "common_topologies":len(g),"ci95_pct":(100*np.expm1(np.quantile(boot,[.025,.975]))).tolist()}


def aggregate(args):
    out = {}
    for panel in ("new","old"):
        out[panel] = {}
        for split in SPECS:
            ana = read(args.root/f"{panel}_{split}_analytic.json")
            raw = {arm: [read(args.root/f"{panel}_{arm}{s}.json") for s in (0,1)] for arm in HASHES}
            if any(z["panel_sha256"] != ana["panel_sha256"] for allz in raw.values() for z in allz):
                raise ValueError("Neural and analytic panels differ")
            rr = {arm:[r for z in lst for r in z["panels"][split]["rows"]] for arm,lst in raw.items()}
            out[panel][split] = {"direction": {a:directions(rows) for a,rows in rr.items()},
                                 "rows":[], "gradient_check":ana["gradient_max_relative_by_head"]}
            extra = args.root/f"{panel}_{split}_budget.json"
            budget = read(extra) if extra.is_file() else None
            if budget is not None and budget["panel_sha256"] != ana["panel_sha256"]:
                raise ValueError("Matched-budget panel differed")
            for h in (0,1):
                opt = {name:{} for name in ana["rows"]}
                for name, by_head in ana["rows"].items():
                    cases = by_head[h]
                    for k in ("last","at_w1_gga_cap","best"):
                        good = [r[k]["total"] for r in cases if r[k] and r[k]["nom_max_deficit"] <= SERVICE_TOL_M]
                        opt[name][k] = {"service":len(good),"n":len(cases),"mean_cost":fmean(good) if good else None,
                                        "probe_vs":effect(rr["probe"],cases,h,k),"zero_vs":effect(rr["zero"],cases,h,k)}
                    opt[name]["feedback_attempts_median"] = median(x["feedback_attempts"] for x in cases)
                    opt[name]["gga_median"] = median(x["gga"]["nominal_calls"] for x in cases)
                    opt[name]["feedback_failures"] = sum(x["feedback_attempts"]-x["gga"]["nominal_calls"] for x in cases)
                    if budget is not None:
                        extended = budget["rows"][name][h]
                        for a,b in zip(cases,extended,strict=True):
                            prefix = [item for item in a["path"] if item[0] <= a["cap"]]
                            if a["witness"] != b["witness"] or prefix != b["path"][:len(prefix)]:
                                raise ValueError("Full budget changed the original accepted path prefix")
                            if b["feedback_attempts"] > b["cap"]:
                                raise ValueError("Budget run overspent the number of forward attempts")
                        good = [r["last"]["total"] for r in extended if r["last"]["nom_max_deficit"] <= SERVICE_TOL_M]
                        opt[name]["spent_w1_budget"] = {
                            "service":len(good), "n":len(extended),
                            "mean_cost":fmean(good) if good else None,
                            "probe_vs":effect(rr["probe"],extended,h,"last"),
                            "gga_median":median(r["gga"]["nominal_calls"] for r in extended),
                            "n_cap":1+STEPS*(1+h),
                        }
                same = compare(rr["zero"],rr["probe"],h)
                rz = [{"witness":r["witness"],"head":h, "last":r["paths"][h][-1],"first":r["paths"][h][0]}
                      for r in rr["zero"]]
                # Including the seed in the paired arithmetic only; bootstrap at the common physical graph.
                same["topology"] = effect(rr["probe"],rz,h,"last")
                out[panel][split]["rows"].append({"neural":same,"analytic":opt})
    _write_json(args.out,out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","frozen","analytic","aggregate"))
    p.add_argument("--panel",type=Path)
    p.add_argument("--weights",type=Path)
    p.add_argument("--root",type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--arm",choices=tuple(HASHES))
    p.add_argument("--seed",type=int,choices=(0,1))
    p.add_argument("--split",choices=tuple(SPECS))
    p.add_argument("--spend-w1-budget",action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    enable_strict_determinism(11)
    if a.mode == "freeze":
        freeze(a.panel,a.out)
    else:
        {"frozen":frozen,"analytic":analytic,"aggregate":aggregate}[a.mode](a)


if __name__ == "__main__":
    main()

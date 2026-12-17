"""Audit the retained policy's own transfer trajectory before any recovery logic."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch

from diagnose_balerma_action_scale import (harmful, matched_direction, qualifies, require_matching, score_gradients,
                                           score_many, tolerance, tv)
from run_fsnet_water import _batches, case_batch
from run_neural_physarum_v2 import _write_json
from src.box_softmax import box_softmax
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file, sha256_tensors
from src.genfp_water_feedback import FeedbackMean
from diagnose_np_feedback_use import Capture
from src.hanoi_hydraulics import HW_KAPPA, WATER_GAMMA_KW, solve_hazen_williams, track_gga_calls
from src.neural_physarum_v2 import rollout
from src.physical_observables import prepare_topology
from src.transport_feedback import HydraulicTransportFeedback
from summarize_np_water_causal import read


EPS = 1 / 256
SEEDS = (0, 1)


def allocation_gap(g, d):
    volume = tv(d).item()
    if volume <= 1e-12:
        return None
    add = (g * d.clamp_min(0.)).sum().item() / volume
    take = (g * (-d).clamp_min(0.)).sum().item() / volume
    return {"move": volume, "receiver_mean": add, "donor_mean": take, "difference": add - take}


def rate(paths):
    counts = Counter()
    for path in paths:
        counts["graphs"] += 1
        served = [i for i, x in enumerate(path) if qualifies(x)]
        counts["ever_service"] += bool(served)
        counts["terminal_service"] += qualifies(path[-1])
        for x, y in zip(path[:-1], path[1:], strict=True):
            if qualifies(x):
                counts["qualified_starts"] += 1
                counts["harmful_steps"] += harmful(x, y)
                counts["service_losses"] += not qualifies(y)
    return dict(counts)


def diagnose(graph, adapter, model, unit):
    chart, topology = adapter.coordinates(graph), prepare_topology(graph)
    with track_gga_calls() as adapt:
        trace = rollout(model.bind(topology, 0.), chart, graph, topology=topology)
    if (adapt.nominal_calls, adapt.n1_calls, adapt.other_calls) != (15, 0, 0):
        raise ValueError("Unexpected solve schedule in native Balerma rollout")
    with track_gga_calls() as audit:
        scores = score_many(torch.cat(trace.shares), graph, adapter)
        rows = []
        for t, (x, next_x, action) in enumerate(zip(trace.shares[:-1], trace.shares[1:], trace.actions, strict=True)):
            before, full = scores[t:t+2]
            if not qualifies(before):
                continue
            small = box_softmax(torch.where(chart.edge_mask, x, 1.).log() + EPS*action, chart)
            small_score, = score_many(small, graph, adapter)
            score, g, diss = score_gradients(x, chart, graph, adapter)
            require_matching(score, before)
            gradient_delta = (g * (small - x)).sum().item()
            true_delta = small_score["total"] - before["total"]
            threshold = tolerance(before)
            sign = ("uphill" if min(gradient_delta, true_delta) > threshold else
                    "downhill" if max(gradient_delta, true_delta) < -threshold else "uncertain")
            row = {"t": t, "start": before, "full": full, "small": small_score,
                   "full_harm": harmful(before, full), "small_direction": sign,
                   "predicted_small_delta": gradient_delta, "exact_small_delta": true_delta,
                   "small_gap_total": allocation_gap(g, small-x), "small_gap_dissipation": allocation_gap(diss, small-x),
                   "full_gap_total": allocation_gap(g, next_x-x),
                   "active_edges": int((chart.edge_mask & ((x <= chart.lower) | (x >= chart.upper))).sum())}
            if row["full_harm"] and sign == "uphill":
                row["toward_unit"] = matched_direction(x, next_x, unit, before, g, graph, adapter)
            rows.append(row)
    if audit.n1_calls:
        raise ValueError("Nominal-only audit cannot score any fault objective")
    served = [t for t, s in enumerate(scores) if qualifies(s)]
    return {"path": scores, "qualified_steps": rows, "counts": rate([scores]),
            "first_service": min(served) if served else None,
            "best_service": min(served, key=lambda t: scores[t]["total"]) if served else None,
            "adapt_calls": adapt.to_dict(), "audit_calls": audit.to_dict()}


def prior_scale_probe(graph, adapter, model):
    chart, topology = adapter.coordinates(graph), prepare_topology(graph)
    direct = Capture(model.bind(topology, 0.))
    trace = rollout(direct, chart, graph, topology=topology, steps=3)
    x1 = trace.shares[1]
    half = box_softmax(torch.where(chart.edge_mask, x1, 1.).log() + .5*trace.actions[1], chart)
    altered = Capture(model.bind(topology, 0.))
    trial = rollout(altered, chart, graph, topology=topology, steps=3,
                    perturb_at_step=lambda t, x: half if t == 2 else x)
    for a, b in zip(direct.states[2][2], altered.states[2][2], strict=True):
        if a is None and b is None:
            continue
        torch.testing.assert_close(a, b, rtol=0., atol=0.)
    rows = {}
    for key, rec, step in (("original", direct, trace), ("half_prior", altered, trial)):
        x = rec.states[2][4]
        small = box_softmax(torch.where(chart.edge_mask, x, 1.).log() + EPS*step.actions[2], chart)
        src, grad, diss = score_gradients(x, chart, graph, adapter)
        final, small_score = score_many(torch.cat((step.shares[3], small)), graph, adapter)
        rows[key] = {"at_t2": src, "next_full": final, "next_small": small_score,
                     "gap_total": allocation_gap(grad, small-x), "gap_dissipation": allocation_gap(diss, small-x),
                     "prior_move": tv(x-x1).item(),
                     "bounds_t2": int((chart.edge_mask & ((x <= chart.lower) | (x >= chart.upper))).sum())}
    return rows


def flow_probe(graph, adapter, model):
    topology, chart = prepare_topology(graph), adapter.coordinates(graph)
    trace = rollout(model.bind(topology, 0.), chart, graph, steps=3, topology=topology)
    x = trace.shares[2]
    q = box_softmax(torch.where(chart.edge_mask, x, 1.).log() + EPS*trace.actions[2], chart) - x
    volume = tv(q).item()
    if volume <= 1e-12:
        raise ValueError("No realized movement for the nominal-flow audit")
    heads = graph.effective_res_heads()[graph.effective_res_mask()]
    uniform = replace(graph, res_heads_node=torch.full_like(graph.effective_res_heads(), heads.mean().item()))
    scores = {}
    for label, case in (("original_heads", graph), ("equal_heads", uniform)):
        score, _, exact = score_gradients(x, chart, case, adapter)
        sol = solve_hazen_williams(chart.to_native(x), case)
        power = WATER_GAMMA_KW * (sol["Q"] * sol["dH"]).masked_fill(~chart.edge_mask[:, None], 0.).mean(1)
        torch.testing.assert_close(power.sum(), power.new_tensor(score["nom_diss_kw"]), rtol=1e-10, atol=1e-10)
        fixed = -(HW_KAPPA / chart.exponent) * power / torch.where(chart.edge_mask, x, 1.)
        values = [float((p*q).sum()) / volume for p in (exact, fixed, exact-fixed)]
        scores[label] = {"cost": score, "exact": values[0], "fixed_flow": values[1], "redistribution": values[2],
                         "heads_m": case.effective_res_heads()[case.effective_res_mask()].tolist()}
    return scores


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    enable_strict_determinism(0)
    graph, adapter, inp = case_batch("balerma", "cpu", HydraulicTransportFeedback(), _batches("cpu"))
    expected = read(args.controls)
    control = expected["rows"]["unit"][0]
    digest = batch_fingerprint(graph)
    if (adapter.lambda_fail != 0. or expected["source_inp_sha256"] != inp
            or expected["graph_sha256"] != digest or control["inputs_sha256"] != digest
            or control["status"] != "scored"):
        raise ValueError("Unexpected nominal-only Balerma witness")
    unit = graph.lengths.new_tensor([control["material"]])
    require_matching(score_many(unit, graph, adapter)[0], control["anchors"]["15"])
    runs = []
    for seed in SEEDS:
        folder = args.warm / f"results/A{seed}"
        saved, ckpt = read(folder / "run.json"), folder / "best.pt"
        if (saved["arm"] != "A" or saved["seed"] != seed or saved["feedback_norm"] != 0.
                or saved["checkpoint_sha256"] != sha256_file(ckpt)):
            raise ValueError("Unexpected frozen A checkpoint")
        model = FeedbackMean().double().eval()
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
        states = sha256_tensors(model.state_dict())
        if args.prior_probe:
            result = prior_scale_probe(graph, adapter, model)
        elif args.flow_probe:
            result = flow_probe(graph, adapter, model)
        else:
            result = diagnose(graph, adapter, model, unit)
        if states != sha256_tensors(model.state_dict()):
            raise ValueError("A controller was updated during evaluation")
        synthetic = {name: rate([r["path"] for r in saved["evaluations"][name]["rows"] if r["weight"] == 0.])
                     for name in ("id", "ood42", "stress")}
        runs.append({"seed": seed, "checkpoint_sha256": sha256_file(ckpt), "synthetic": synthetic, "balerma": result})
        print(f"seed={seed} Balerma={result if args.prior_probe or args.flow_probe else result['counts']}", flush=True)
    _write_json(args.out, {"runs": runs, "source_sha256": sha256_file(Path(__file__)), "graph_sha256": digest,
                          "inp_sha256": inp, "small_logit_scale": EPS, "controls_sha256": sha256_file(args.controls),
                          "prior_probe": args.prior_probe, "flow_probe": args.flow_probe})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("warm", "controls", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prior-probe", action="store_true")
    modes.add_argument("--flow-probe", action="store_true")
    run(parser.parse_args())

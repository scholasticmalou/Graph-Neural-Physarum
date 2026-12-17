"""Offline line probes for the frozen NP policy's post-service Balerma updates."""

import argparse
from collections import Counter
import math
from pathlib import Path

import torch

from benchmark_np_water_anchors import water_score
from diagnose_np_water_equal_tv import align
from run_fsnet_water import _batches, _record, case_batch, restore_tangent
from run_neural_physarum_v2 import _write_json
from src.box_softmax import box_softmax
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file, sha256_tensors
from src.hanoi_hydraulics import track_gga_calls
from src.neural_physarum_v2 import rollout
from src.transport_feedback import HydraulicTransportFeedback
from summarize_np_water_causal import read, read_arm
from train_np_water_anchors import SERVICE_TOL_M


FRACTIONS = (0., 1 / 1024, 1 / 256, 1 / 64, 1 / 16, 1 / 4, 1 / 2, 1.)
SEEDS = (0, 1)


def qualifies(row):
    return row["nom_max_deficit"] <= SERVICE_TOL_M


def tolerance(score):
    return max(1e-8, 1e-8 * abs(score["total"]))


def harmful(before, after):
    return qualifies(before) and (
        not qualifies(after) or after["total"] > before["total"] + tolerance(before)
    )


def classify(scores, slope):
    before = scores[0]
    if len(scores) != len(FRACTIONS) or not math.isfinite(slope) or not harmful(before, scores[-1]):
        raise ValueError("Classification requires a qualified start and a failed full update")
    limit = before["total"] - tolerance(before)
    if any(qualifies(row) and row["total"] < limit for row in scores[1:-1]):
        return "smaller_step_improves"
    if slope > tolerance(before):
        return "locally_uphill"
    return "unresolved"


def scaled_line(x, full):
    f = x.new_tensor(FRACTIONS[1:-1])[:, None]
    return torch.cat((x, x + f * (full - x), full))


def require_matching(a, b):
    error = max(abs(a[key] - b[key]) / max(1., abs(b[key])) for key in b)
    if error > 1e-9 or qualifies(a) != qualifies(b):
        raise ValueError(f"Exact replay differs from its archived state: {error:.3g}")
    return error


@torch.no_grad()
def score_many(shares, graph, adapter):
    if graph.batch_size != 1:
        raise ValueError("This stage probes one physical graph, not mixed candidates")
    rows = []
    for chunk in shares.split(4):
        repeated = graph.slice(torch.zeros(chunk.size(0), dtype=torch.long, device=chunk.device))
        chart = adapter.coordinates(repeated)
        chart.require_feasible(chunk, atol=1e-12)
        scores = water_score(chunk, chart, repeated, adapter)
        rows.extend(_record(scores, i) for i in range(chunk.size(0)))
    return rows


@torch.enable_grad()
def score_gradients(x, chart, graph, adapter):
    """Use gradients only as an offline check of the realized material ray."""
    u = x.detach().requires_grad_()
    values = water_score(u, chart, graph, adapter)
    total = torch.autograd.grad(values["total"].sum(), u, retain_graph=True)[0]
    diss = torch.autograd.grad(values["nom_diss_kw"].sum(), u)[0]
    if not (total.isfinite().all() and diss.isfinite().all()):
        raise FloatingPointError("Nonfinite exact gradient at the probe source")
    return _record(values), total.detach(), diss.detach()


def tv(d):
    return .5 * d.abs().sum()


@torch.no_grad()
def matched_direction(x, full, other, before, gradient, graph, adapter):
    (a, b), _, _, joined = align(x, full, other)
    volume = joined.item()
    if volume <= 1e-12:
        return {"status": "zero_comparable_move", "common_move": volume}
    torch.testing.assert_close(torch.stack((tv(a - x), tv(b - x))),
                               x.new_full((2,), volume), atol=1e-12, rtol=0.)
    score_a, score_b = score_many(torch.cat((a, b)), graph, adapter)
    da, db = a - x, b - x
    improves = qualifies(score_b) and score_b["total"] < before["total"] - tolerance(before)
    return {"status": "scored", "common_move": volume, "original": score_a, "alternative": score_b,
            "original_local_slope": (gradient * da).sum().item(),
            "alternative_local_slope": (gradient * db).sum().item(),
            "alternative_improves_on_staying": improves,
            "relative_direction_difference": (tv(da - db) / volume).item()}


@torch.no_grad()
def probe_seed(model, graph, adapter, unit, archived):
    chart = adapter.coordinates(graph)
    states = []
    hook = model.register_forward_pre_hook(lambda _, args: states.append(args))
    try:
        trace = rollout(model, chart, graph)
    finally:
        hook.remove()
    scores = score_many(torch.cat(trace.shares), graph, adapter)
    replay_err = max(require_matching(scores[int(t)], s) for t, s in archived.items())
    rows = []
    for t, (before, after) in enumerate(zip(scores[:-1], scores[1:], strict=True)):
        if not harmful(before, after):
            continue
        x, full = trace.shares[t:t + 2]
        if not torch.equal(states[t][4], x):
            raise ValueError("The action input and scored state differ")
        material = scaled_line(x, full)
        amount = tv(full - x).item()
        levels = material.new_tensor(FRACTIONS)
        moved = .5 * (material - x).abs().sum(1)
        torch.testing.assert_close(moved, amount * levels, atol=1e-12, rtol=0.)
        scored = score_many(material, graph, adapter)
        require_matching(scored[0], before)
        require_matching(scored[-1], after)
        source, gradient, diss = score_gradients(x, chart, graph, adapter)
        require_matching(source, before)
        slope = (gradient * (full - x)).sum().item()
        finite_secant = (scored[1]["total"] - before["total"]) / FRACTIONS[1]
        label = classify(scored, slope)
        row = {"start": t, "end": t + 1, "classification": label, "amount": amount, "line": scored,
               "total_slope": slope, "dissipation_slope": (diss * (full - x)).sum().item(),
               "smallest_positive_secant": finite_secant,
               "direction_sign_agrees": slope * finite_secant > 0.}
        if label == "locally_uphill":
            obs, top, hidden, _, _, initial = states[t]
            if hidden is None:
                raise ValueError("Locally uphill eligible state lacks recurrent history")
            raw, _ = model(obs, top, None, chart, x, initial)
            reset = box_softmax(torch.where(chart.edge_mask, x, 1.).log() + raw, chart)
            row["zero_memory"] = matched_direction(x, full, reset, before, gradient, graph, adapter)
            row["toward_unit"] = matched_direction(x, full, unit, before, gradient, graph, adapter)
            row["unit_direction_slope"] = (gradient * (unit - x)).sum().item()
        rows.append(row)
    return {"original_path": scores, "selected_rows": rows,
            "counts": dict(Counter(r["classification"] for r in rows)),
            "replay_max_error": replay_err}


def run(args):
    torch.set_num_threads(1)
    enable_strict_determinism(0)
    device = torch.device(args.device)
    graph, adapter, inp = case_batch("balerma", device, HydraulicTransportFeedback(), _batches(device))
    expected, controls = read(args.replay), read(args.controls)
    digest = batch_fingerprint(graph)
    control = controls["rows"]["unit"][0]
    if (adapter.lambda_fail != 0. or expected["case"] != "balerma" or controls["case"] != "balerma"
            or expected["graph_sha256"] != digest or controls["graph_sha256"] != digest
            or expected["inp_sha256"] != inp or controls["source_inp_sha256"] != inp
            or control["inputs_sha256"] != digest or control["status"] != "scored"):
        raise ValueError("Offline direction witness or anchors do not match the same nominal-only graph")
    unit = graph.lengths.new_tensor([control["material"]])
    require_matching(score_many(unit, graph, adapter)[0], control["anchors"]["15"])
    runs = {}
    for seed in SEEDS:
        path = args.references / f"tangent{seed}/best_e35.pt"
        record = read_arm(args.references, "tangent", seed, 35)
        archive = expected["runs"][str(seed)]
        if archive["checkpoint_sha256"] != record["checkpoint_sha256"]:
            raise ValueError("Balerma anchor belongs to another policy")
        model = restore_tangent(path, record, device)
        weight_hash = sha256_tensors(model.state_dict())
        with track_gga_calls() as calls:
            result = probe_seed(model, graph, adapter, unit, archive["scores"])
        if (weight_hash != sha256_tensors(model.state_dict()) or sha256_file(path) != record["checkpoint_sha256"]
                or calls.n1_calls != 0):
            raise ValueError("Policy or nominal-only physics changed during offline probing")
        runs[str(seed)] = {**result, "checkpoint_sha256": record["checkpoint_sha256"], "calls": calls.to_dict()}
        print(f"seed={seed} harmful={len(result['selected_rows'])} counts={result['counts']}", flush=True)
    _write_json(args.out, {"case": "balerma", "graph_sha256": digest, "inp_sha256": inp,
                          "service_tolerance_m": SERVICE_TOL_M, "fractions": FRACTIONS, "runs": runs,
                          "controls_sha256": sha256_file(args.controls), "replay_sha256": sha256_file(args.replay),
                          "implementation_sha256": sha256_file(Path(__file__))})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--references", type=Path, required=True)
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--controls", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(p.parse_args())

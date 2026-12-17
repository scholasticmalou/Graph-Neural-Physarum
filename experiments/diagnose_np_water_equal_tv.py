"""Offline, same-state comparison of the neural and first Fixed material proposals."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

import run_genfp as datasets
from benchmark_np_water_anchors import water_score
from diagnose_np_water_sensor_action import TRAIN_ROOT, load_policy
from run_neural_physarum_v2 import BATCH_SIZE, _chunks, _write_json
from src.determinism import batch_fingerprint, collect_provenance, enable_strict_determinism
from src.genfp_factorized import ConstantGlobalScalePolicy
from src.genfp_rollout import compute_initial_step_scale
from src.hanoi_hydraulics import track_gga_calls
from src.material_update import material_mirror_step
from src.neural_physarum_v2 import rollout
from src.transport_feedback import HydraulicTransportFeedback
from summarize_np_water_causal import two_way_ci

TOL = 1e-4
STEPS = range(11, 16)
FIELDS = ("total", "nom_max_deficit", "nom_diss_kw", "mean_n1_obj")


def fixed_first(chart, x, base):
    # This is trial zero of the published-in-project Fixed control, before acceptance.
    eta = compute_initial_step_scale(chart, x, base.share_benefit, base.left_share_benefit)
    response = ConstantGlobalScalePolicy(0.75).bind_rollout()(chart, x, base)
    return material_mirror_step(chart, x, base.share_benefit, eta=eta, response=response,
                                left_share_benefit=base.left_share_benefit).shares


def align(x, np_next, fixed_next):
    d_np, d_fix = np_next - x, fixed_next - x
    tv_np, tv_fix = (0.5 * d.abs().sum(-1, keepdim=True) for d in (d_np, d_fix))
    tv = torch.minimum(tv_np, tv_fix)
    matched = tuple(x + d * (tv / amount.clamp_min(torch.finfo(x.dtype).tiny))
                    for d, amount in ((d_np, tv_np), (d_fix, tv_fix)))
    return matched, tv_np, tv_fix, tv


def gather_score(score, index):
    row = {key: score[key][index].item() for key in FIELDS}
    if not all(np.isfinite(value) for value in row.values()):
        raise FloatingPointError("Nonfinite exact candidate score")
    return row


@torch.no_grad()
def diagnose(model, batch, adapter):
    rows, timers = [], {}
    for chunk in _chunks(batch, BATCH_SIZE):
        chart = adapter.coordinates(chunk)
        synchronize = (lambda: torch.cuda.synchronize(chunk.lengths.device)) if chunk.lengths.is_cuda else lambda: None
        synchronize()
        tick = time.perf_counter()
        with track_gga_calls() as rollout_calls:
            trajectory = rollout(model, chart, chunk)
        synchronize()
        timers["rollout_seconds"] = timers.get("rollout_seconds", 0.) + time.perf_counter() - tick
        if rollout_calls.nominal_calls != 15 or rollout_calls.n1_calls != 0:
            raise ValueError("Unexpected neural water solve schedule")
        tick = time.perf_counter()
        with track_gga_calls() as offline:
            for step in STEPS:
                x, y = trajectory.shares[step - 1:step + 1]
                source = adapter.evaluate_for_update(x, chunk, material_atol=1e-10)
                eligible = (source.scores["nom_max_deficit"] <= TOL).nonzero().flatten()
                if not eligible.numel():
                    continue
                sub = chunk.slice(eligible)
                sub_chart = adapter.coordinates(sub)
                x, y = x[eligible], y[eligible]
                # Step size is graph-specific in the existing Fixed implementation.
                proposals = []
                for j, index in enumerate(eligible.tolist()):
                    one = chunk.slice(slice(index, index + 1))
                    from dataclasses import replace
                    select = lambda value: value[index:index + 1] if value is not None else None
                    fb = replace(source, share_benefit=select(source.share_benefit),
                                 left_share_benefit=select(source.left_share_benefit))
                    proposals.append(fixed_first(adapter.coordinates(one), x[j:j + 1], fb))
                fix = torch.cat(proposals)
                (eq_np, eq_fix), tv_np, tv_fix, tv = align(x, y, fix)
                candidates = torch.cat((x, y, fix, eq_np, eq_fix))
                combo = sub.slice(torch.arange(sub.batch_size, device=x.device).repeat(5))
                combo_chart = adapter.coordinates(combo)
                combo_chart.require_feasible(candidates, atol=1e-10)
                scores = water_score(candidates, combo_chart, combo, adapter)
                for j, index in enumerate(eligible.tolist()):
                    row = {"inputs_sha256": batch_fingerprint(chunk.slice(slice(index, index + 1))),
                           "step": step, "np_tv": tv_np[j].item(), "fixed_tv": tv_fix[j].item(),
                           "matched_tv": tv[j].item()}
                    for k, label in enumerate(("before", "np", "fixed", "equal_np", "equal_fixed")):
                        row[label] = gather_score(scores, k * sub.batch_size + j)
                    if not np.isclose(row["before"]["total"], source.objective[index].item(), rtol=1e-9):
                        raise ValueError("Fixed feedback and offline score disagree at the same material state")
                    if row["before"]["nom_max_deficit"] > TOL:
                        raise ValueError("Service predicate differs across scorers")
                    rows.append(row)
        synchronize()
        timers["offline_seconds"] = timers.get("offline_seconds", 0.) + time.perf_counter() - tick
        for phase, counts in (("rollout", rollout_calls), ("offline", offline)):
            for key, value in counts.to_dict().items():
                key = f"{phase}_{key}"
                timers[key] = timers.get(key, 0) + value
    return rows, timers


def summarize(runs, hashes):
    result = {"eligible_steps": sum(len(run["rows"]) for run in runs)}
    result["zero_tv_steps"] = sum(row["matched_tv"] <= 2e-12 for run in runs for row in run["rows"])
    for label, a, b in (("original", "np", "fixed"), ("equal", "equal_np", "equal_fixed")):
        filtered = [[r for r in run["rows"] if label == "original" or r["matched_tv"] > 2e-12] for run in runs]
        result[label] = {"rows": sum(map(len, filtered)),
                         "service_kept": {name: sum(r[name]["nom_max_deficit"] <= TOL
                                                   for run in filtered for r in run) for name in (a, b)}}
        for field in ("service", "total", "nom_diss_kw", "mean_n1_obj"):
            delta = (lambda r: 100 * ((r[a]["nom_max_deficit"] <= TOL) - (r[b]["nom_max_deficit"] <= TOL))) if field == "service" else (
                lambda r: 100 * (r[a][field] - r[b][field]) / r["before"][field])
            values = np.full((len(runs), len(hashes)), np.nan)
            for i, rows in enumerate(filtered):
                for j, digest in enumerate(hashes):
                    ds = [delta(r) for r in rows if r["inputs_sha256"] == digest]
                    if ds:
                        values[i, j] = np.mean(ds)
            result[label][field + "_delta"] = two_way_ci(values)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    enable_strict_determinism(0)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    specs = datasets._split_specs("water", False)["validation"]
    batch = datasets.generate_synthetic_water_dataset(**specs, dtype=torch.float64).to(device)
    digest = batch_fingerprint(batch)
    refs = json.loads((TRAIN_ROOT / "selection_refs.json").read_text(encoding="utf-8"))
    if digest != refs["selection_split_sha256"]:
        raise ValueError("Frozen validation graph fingerprint mismatch")
    hashes = [batch_fingerprint(one) for one in _chunks(batch, 1)]
    adapter, runs = HydraulicTransportFeedback(), []
    for seed in range(5):
        model, meta = load_policy(seed, adapter, device, digest)
        rows, timers = diagnose(model, batch, adapter)
        print(f"seed={seed} eligible_steps={len(rows)} telemetry={timers}", flush=True)
        runs.append({**meta, "rows": rows, "telemetry": timers})
    payload = {"device": str(device), "validation_sha256": digest, "graph_sha256": hashes,
               "provenance": collect_provenance(source_files=[Path(__file__), Path("src/genfp_rollout.py"),
                   Path("src/material_update.py"), Path("src/transport_feedback.py"),
                   Path("experiments/benchmark_np_water_anchors.py"), Path("src/neural_physarum_v2.py")],
                   checkpoint_files=[TRAIN_ROOT / f"tangent{seed}" / "best_e105.pt" for seed in range(5)]),
               "service_tolerance_m": TOL, "steps": list(STEPS),
               "summary": summarize(runs, hashes), "runs": runs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    _write_json(args.out, payload)
    print(json.dumps(payload["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()

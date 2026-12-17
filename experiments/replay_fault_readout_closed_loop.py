"""Frozen whole-trajectory intervention on only the added fault-readout signal."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

import run_genfp as datasets
from run_neural_physarum_v2 import BATCH_SIZE, _write_json
from src.determinism import batch_fingerprint, collect_provenance, enable_strict_determinism, sha256_tensors
from src.transport_feedback import HydraulicTransportFeedback
from summarize_fault_readout_comparison import ARMS, SEEDS, paired_records, restore
from summarize_np_water_causal import (
    PATH_FIELDS, SERVICE_TOL_M, SPLITS, VIEWS, contrast, delivery, paired, timing, two_way_ci,
    validate_evaluations,
)
from train_np_water_anchors import evaluate

CELLS = ("concat_on", "action_on", "concat_off", "action_off")
COMPONENTS = ("total", "nom_diss_kw", "weighted_n1", "nom_pressure_penalty")


def replay(model, adapter, batch, graph_count, *, muted):
    counter = {"calls": 0, "nonzero_inputs": 0}

    def mute(_model, args):
        obs = args[0]
        if obs.fault_covariance is None:
            raise ValueError("Intervention has no added fault covariance to mute")
        counter["calls"] += 1
        counter["nonzero_inputs"] += int(obs.fault_covariance.count_nonzero() > 0)
        return (replace(obs, fault_covariance=torch.zeros_like(obs.fault_covariance)), *args[1:])

    telemetry = []
    if muted:
        with model.register_forward_pre_hook(mute):
            rows = evaluate(model, adapter, batch, full=True, telemetry=telemetry)
    else:
        rows = evaluate(model, adapter, batch, full=True, telemetry=telemetry)
    validate_evaluations(rows, graph_count, full_path=True)
    counts = timing([{"telemetry": {"replay": telemetry}}], "replay", graph_count, "tangent")
    if counter["calls"] != (15 * ((graph_count + BATCH_SIZE - 1) // BATCH_SIZE) if muted else 0):
        raise ValueError("The intervention did not cover exactly the intended adaptation steps")
    return {"rows": rows, "solve_counts": counts, "interventions": counter}


def archived_parity(expected, actual):
    left, right = paired(expected, actual)
    absolute, normalized = 0., 0.
    for digest, truth in left.items():
        replayed = right[digest]
        if truth["best_service_step"] != replayed["best_service_step"]:
            raise ValueError(f"BEST_SERVICE replay mismatch: {digest}")
        for a, b in zip(truth["path"], replayed["path"], strict=True):
            if (a["nom_max_deficit"] <= SERVICE_TOL_M) != (b["nom_max_deficit"] <= SERVICE_TOL_M):
                raise ValueError(f"Service class replay mismatch: {digest}")
            for k in PATH_FIELDS:
                delta = abs(a[k] - b[k])
                absolute = max(absolute, delta)
                normalized = max(normalized, delta / max(1., abs(a[k])))
                if delta > 1e-7 + 1e-8 * abs(a[k]):
                    raise ValueError(f"Numeric replay mismatch in {k}: {digest}; {a[k]} != {b[k]}")
    return {"max_absolute_error": absolute, "max_error_divided_by_max_of_abs_and_one": normalized}


def outcome(row, view):
    score = row["best_service"] if view == "best_service" else row["anchors"][view]
    return score if score is not None and score["nom_max_deficit"] <= SERVICE_TOL_M else None


def components(score, weight):
    total, nominal, n1 = score["total"], score["nom_diss_kw"], weight * score["mean_n1_obj"]
    return np.array([total, nominal, n1, total - nominal - n1])


def decomposition(cells, view, weight):
    row_sets = [{key: {r["inputs_sha256"]: r for r in cells[key][i]} for key in CELLS}
                for i in range(len(SEEDS))]
    reference_keys = sorted(row_sets[0]["concat_on"])
    fields = ("online_gap", "muted_gap", "online_differential", "action_signal_effect", "concat_signal_effect")
    arrays = {k: np.full((len(SEEDS), len(reference_keys), len(COMPONENTS)), np.nan) for k in fields}
    for i, seed in enumerate(row_sets):
        if any(sorted(rows) != reference_keys for rows in seed.values()):
            raise ValueError("Different graph identities in four-cell decomposition")
        for j, digest in enumerate(reference_keys):
            scores = [outcome(seed[cell][digest], view) for cell in CELLS]
            if any(s is None for s in scores):
                continue
            c, a, c_off, a_off = (components(s, weight) for s in scores)
            denom = c[0] / 100.
            for key, value in zip(fields, (a-c, a_off-c_off, (a-a_off)-(c-c_off), a-a_off, c-c_off), strict=True):
                arrays[key][i, j] = value / denom
    if not np.allclose(arrays["online_gap"], arrays["muted_gap"] + arrays["online_differential"],
                       equal_nan=True, atol=1e-10, rtol=1e-10):
        raise ValueError("Four-cell cost decomposition failed")
    return {
        "joint4_per_seed": np.isfinite(arrays["online_gap"][..., 0]).sum(axis=1).tolist(),
        "by_component": {component: {name: {
            **two_way_ci(a[..., k]),
            "per_seed": [float(row[np.isfinite(row)].mean()) if np.isfinite(row).any() else None
                         for row in a[..., k]],
        } for name, a in arrays.items()} for k, component in enumerate(COMPONENTS)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    enable_strict_determinism(0)
    torch.set_num_threads(1)
    device = torch.device("cpu")
    adapter = HydraulicTransportFeedback()
    specs = datasets._split_specs("water", False)
    data = {split: datasets.generate_synthetic_water_dataset(**specs[split], dtype=torch.float64)
            for split in ("validation", *SPLITS)}
    records = paired_records(args.checkpoints, adapter, batch_fingerprint(data["validation"]))
    paths, runs = [], {s: {} for s in SPLITS}
    for arm in ARMS:
        for i, seed in enumerate(SEEDS):
            path = args.checkpoints / f"{arm}{seed}" / "best_e35.pt"
            paths.append(path)
            model = restore(path, records[arm][i], device)
            initial = sha256_tensors(model.state_dict())
            for split, cases in SPLITS.items():
                on = replay(model, adapter, data[split], cases, muted=False)
                on["archive_parity"] = archived_parity(records[arm][i]["evaluations"][split], on["rows"])
                runs[split].setdefault(f"{arm}_on", []).append(on)
                off = replay(model, adapter, data[split], cases, muted=True)
                runs[split].setdefault(f"{arm}_off", []).append(off)
                print(f"{arm} seed={seed} {split} replay checked against archived on path", flush=True)
            if initial != sha256_tensors(model.state_dict()):
                raise ValueError("Frozen policy was changed by the replay")
    report = {}
    for split in SPLITS:
        cells = {k: [r["rows"] for r in runs[split][k]] for k in CELLS}
        report[split] = {
            "delivery": {k: delivery(sum(rows, []), VIEWS, SERVICE_TOL_M) for k, rows in cells.items()},
            "decomposition": {v: decomposition(cells, v, adapter.lambda_fail) for v in VIEWS},
            "action_vs_concat_on": {v: contrast(cells["action_on"], cells["concat_on"], v, SERVICE_TOL_M) for v in VIEWS},
            "action_vs_concat_off": {v: contrast(cells["action_off"], cells["concat_off"], v, SERVICE_TOL_M) for v in VIEWS},
            "intervention": {arm: {v: contrast(cells[f"{arm}_on"], cells[f"{arm}_off"], v, SERVICE_TOL_M) for v in VIEWS}
                             for arm in ARMS},
        }
    result = {
        "device": str(device), "seeds": list(SEEDS), "scores": report, "runs": runs,
        "provenance": collect_provenance(source_files=[Path(__file__), Path("src/neural_physarum_v2.py"),
            Path("src/physical_observables.py"), Path("experiments/train_np_water_anchors.py"),
            Path("experiments/benchmark_np_water_anchors.py"),
            Path("experiments/protocols/GENFP_FAULT_READOUT_CLOSED_LOOP_REPLAY_2026-12-11.md")],
            checkpoint_files=paths),
    }
    _write_json(args.out, result)
    print(args.out, flush=True)


if __name__ == "__main__":
    main()

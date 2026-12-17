"""Pair complete history runs with the frozen no-history suite-A controls."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from collect_genfp_linear import SEEDS, SPLIT_NAMES, _gaps, _objectives, _read_metrics
from run_genfp import EDGE_HISTORY, FAST_CUDA_LINEAR, LINEAR_TRANSFER_TASK, _source_hashes, sha256_file


def _verify_pair(control_dir, history_dir, seed):
    control = _read_metrics(control_dir, seed)
    history = _read_metrics(history_dir, seed)
    if control is None or history is None:
        raise ValueError(f"Missing full suite-A result for seed {seed}")
    if control["suite"] != "synthetic" or history["suite"] != "synthetic":
        raise ValueError("This comparison is for synthetic linear suite A only")
    added = dict(history["protocol"])
    backend = added.pop("cuda_backend", None)
    if backend not in (None, FAST_CUDA_LINEAR) or added.pop("edge_history", None) != EDGE_HISTORY or added != control["protocol"]:
        raise ValueError(f"Pair differs outside the observation protocol: seed {seed}")
    unchanged = dict(history["source_sha256"])
    reference = dict(control["source_sha256"])
    if backend == FAST_CUDA_LINEAR:
        if unchanged != _source_hashes(history["protocol"]) or history["determinism"]["device_name"] == "cpu":
            raise ValueError(f"Unverified optimized CUDA source or device: seed {seed}")
        # The rollout's optional solver hook is the only shared source file changed for this backend.
        reference.pop("genfp_rollout")
        for name in ("genfp_rollout", "material_cuda", "_material_cuda_kernel", "transport_cuda"):
            unchanged.pop(name)
    if not unchanged.pop("genfp_history", None) or unchanged != reference:
        raise ValueError(f"Underlying model or solver changed: seed {seed}")
    if control["train_split_sha256"] != history["train_split_sha256"]:
        raise ValueError(f"Training or validation data changed: seed {seed}")
    for folder, record in ((control_dir, control), (history_dir, history)):
        path = folder / "edge_policy.pt"
        if sha256_file(path) != record["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed after evaluation: {path}")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["lr"] != 0.003 or saved["weight_sha256"] != record["weight_sha256"]:
            raise ValueError(f"Learning rate or recorded weights changed: {path}")
    return control, history


def _summary(control, history, refs):
    gaps = {}
    for label, rows, mode in (
        ("unit", control, "unit"), ("no_history", control, "neural"), ("edge_history", history, "neural"),
    ):
        per_seed = [_gaps(row[mode], refs) for row in rows]
        gaps[label] = {"gap_pct": mean(per_seed), "seed_std_pp": stdev(per_seed), "per_seed_gap_pct": per_seed}

    old, new = (np.array([row["neural"] for row in group]) for group in (control, history))
    unit_old, unit_new = (np.array([row["unit"] for row in group]) for group in (control, history))
    np.testing.assert_allclose(unit_new, unit_old, rtol=1e-6, atol=1e-12, err_msg="Unit control changed")
    paired = 100.0 * (new.mean(axis=0) / old.mean(axis=0) - 1.0)
    rng = np.random.default_rng(20261206)
    indices = rng.integers(len(paired), size=(10_000, len(paired)))
    interval = np.quantile(paired[indices].mean(axis=-1), [0.025, 0.975])
    gaps["history_vs_no_history"] = {
        "mean_relative_objective_pct": float(paired.mean()), "wins": int((paired < 0).sum()),
        "graph_bootstrap95_pct": interval.tolist(),
        "paired_seed_relative_pct": (100.0 * (new / old - 1.0)).mean(axis=-1).tolist(),
    }
    return gaps


def collect(control_root, history_root):
    audit = json.loads((control_root / "linear_protocol_audit.json").read_text(encoding="utf-8"))
    path = control_root / "frozen" / "outputs" / "phase2_3_unified" / "phase2_3_unified_results.json"
    if sha256_file(path) != audit["archive_sha256"]["synthetic"]:
        raise ValueError("Original reference archive changed")
    archive = json.loads(path.read_text(encoding="utf-8"))["synthetic"][LINEAR_TRANSFER_TASK]
    pairs = []
    for seed in SEEDS:
        parent = control_root if seed < 2 else control_root / "cpu_queue"
        pairs.append(_verify_pair(parent / f"{LINEAR_TRANSFER_TASK}_s{seed}", history_root / "runs" / f"seed{seed}", seed))
    output = {
        "complete": True, "task": LINEAR_TRANSFER_TASK, "control_root": str(control_root),
        "history_root": str(history_root), "history": EDGE_HISTORY, "seeds": SEEDS,
        "history_backend_by_seed": [pair[1]["protocol"].get("cuda_backend", "reference") for pair in pairs],
        "device_by_seed": [[r["determinism"]["device_name"] for r in pair] for pair in pairs],
        "rows": {},
    }
    for split, archived_key in SPLIT_NAMES.items():
        refs = archive[archived_key]["methods"]["Best_Known_Ref"]["per_graph_mean_total"]
        fingerprint = audit["synthetic"][LINEAR_TRANSFER_TASK][split]["input_sha256"]
        control, history = (
            [_objectives(pair[i], split, fingerprint, len(refs)) for pair in pairs] for i in (0, 1)
        )
        output["rows"][split] = {"graphs": len(refs), **_summary(control, history, refs)}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-root", type=Path, required=True)
    parser.add_argument("--history-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = collect(args.control_root, args.history_root)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print("complete=True")

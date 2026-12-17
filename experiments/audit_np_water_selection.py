"""Audit available NP water checkpoints under the feasible-first selection rule.

This deliberately audits only checkpoints that were actually archived. It does
not reconstruct missing per-epoch model states or claim a full historical
re-ranking when those states are unavailable.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

import torch

import run_genfp as datasets
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file
from src.neural_physarum_v2 import NeuralPhysarumV2
from src.transport_feedback import HydraulicTransportFeedback
from train_np_water_anchors import SERVICE_TOL_M, evaluate, evaluate_fixed


def _evaluate(model, adapter, batch, unit):
    rows = []
    for row in evaluate(model, adapter, batch, full=False):
        digest = row["inputs_sha256"]
        score = row["anchors"]["15"]
        objective = score["total"]
        unit_value = unit[digest]
        deficit = score["nom_max_deficit"]
        rows.append({
            "inputs_sha256": digest,
            "objective": objective,
            "unit_objective": unit_value,
            "log_ratio": math.log(objective) - math.log(unit_value),
            "service_feasible": bool(deficit <= SERVICE_TOL_M),
            "nom_max_deficit": deficit,
        })
    feasible = sum(row["service_feasible"] for row in rows)
    return {
        "feasible_count": feasible,
        "feasible_rate": feasible / len(rows),
        "mean_raw": fmean(row["objective"] for row in rows),
        "mean_log_ratio": fmean(row["log_ratio"] for row in rows),
        "mean_log_ratio_feasible": fmean(row["log_ratio"] for row in rows if row["service_feasible"])
        if feasible else None,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    enable_strict_determinism(0)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    adapter = HydraulicTransportFeedback()
    specs = datasets._split_specs("water", False)

    def make_batch(name):
        return datasets.generate_synthetic_water_dataset(**specs[name], dtype=torch.float64).to(device)

    selection = make_batch("validation")
    unit_rows = evaluate_fixed(adapter, selection, 1.0, full=False)
    unit = {row["inputs_sha256"]: float(row["anchors"]["15"]["total"]) for row in unit_rows}
    if len(unit) != len(unit_rows):
        raise ValueError("Duplicate Unit validation fingerprint")

    rows = []
    for pressure in ("tangent",):
        for seed in range(5):
            root = args.artifact_dir / f"{pressure}{seed}"
            history = json.loads((root / "history.json").read_text(encoding="utf-8"))
            max_service = max(row["service_t15"] for row in history)
            for label in ("best_e35.pt", "best_e105.pt"):
                checkpoint = root / label
                protocol = json.loads((root / f"protocol_e{label[6:-3]}.json").read_text(encoding="utf-8"))
                if sha256_file(checkpoint) != protocol["checkpoint_sha256"]:
                    raise ValueError(f"Checkpoint SHA-256 mismatch: {checkpoint}")
                saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                model = NeuralPhysarumV2(
                    3, width=int(saved["width"]), observation_encoding="bounded",
                    pressure=pressure, emergency_offset=float(saved["emergency_offset"]),
                ).to(device=device, dtype=torch.float64)
                model.load_state_dict(saved["state_dict"])
                model.eval()
                metrics = _evaluate(model, adapter, selection, unit)
                rows.append({
                    "pressure": pressure,
                    "seed": seed,
                    "checkpoint": label,
                    "checkpoint_sha256": sha256_file(checkpoint),
                    "saved_epoch": int(saved["epoch"]),
                    "archive_validation_match": protocol["selection_sha256"] == batch_fingerprint(selection),
                    "logged_max_service": max_service,
                    "logged_max_service_epochs": [row["epoch"] for row in history
                                                  if row["service_t15"] == max_service],
                    "logged_checkpoint_service": history[saved["epoch"]]["service_t15"],
                    **{key: value for key, value in metrics.items() if key != "rows"},
                    "rows": metrics["rows"],
                })

    if not rows:
        raise FileNotFoundError("No archived water checkpoints found")
    payload = {
        "protocol": "GENFP_NP_WATER_CAUSAL_GATE_2026-12-10",
        "artifact_dir": str(args.artifact_dir),
        "selection_split_sha256": batch_fingerprint(selection),
        "unit_reference_scope": "recomputed on the frozen validation split",
        "unit_rows": unit_rows,
        "available_checkpoint_scope": sorted({row["checkpoint"] for row in rows}),
        "full_epoch_rerank_available": False,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "rows": len(rows),
        "scope": payload["available_checkpoint_scope"],
        "full_epoch_rerank_available": False,
        "out": str(args.out),
    }))


if __name__ == "__main__":
    main()

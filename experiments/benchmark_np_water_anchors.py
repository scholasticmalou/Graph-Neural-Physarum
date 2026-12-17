"""Measure Phase 2 exact hydraulic scoring and backward at the three anchors."""

import argparse
from dataclasses import asdict
from pathlib import Path
from statistics import median
import time

import torch

from run_genfp import _split_specs, generate_synthetic_water_dataset
from run_neural_physarum_v2 import _write_json
from src.determinism import batch_fingerprint, enable_strict_determinism
from src.hanoi_hydraulics import compute_hanoi_objective, track_gga_calls
from src.neural_physarum_v2 import BACKBONES, PHYSPROP_MODES, NeuralPhysarumV2, rollout
from src.transport_feedback import HydraulicTransportFeedback


ANCHORS = (5, 10, 15)


def water_score(shares, chart, batch, adapter):
    return compute_hanoi_objective(
        chart.to_native(shares), batch,
        lambda_fail=adapter.lambda_fail, nom_head_weight=adapter.nom_head_weight,
        n1_head_weight=adapter.n1_head_weight, d_fail_ratio=adapter.d_fail_ratio,
        smooth_tau=adapter.smooth_tau, n1_h_min_offset=adapter.n1_h_min_offset,
    )


def anchor_loss(values):
    weights = values.new_tensor([0.8 ** (15 - step) for step in ANCHORS])
    return (weights[:, None] * values.log()).sum(0).mean() / weights.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--observation", choices=("legacy", "tangent", "exact"), default="legacy")
    parser.add_argument("--backbone", choices=BACKBONES, default="gnn")
    parser.add_argument("--physprop-mode", choices=PHYSPROP_MODES, default="full")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.backbone == "gnn" and args.physprop_mode != "full":
        parser.error("PhysProp modes require --backbone physprop")
    if args.backbone == "physprop" and args.observation != "tangent":
        parser.error("--backbone physprop requires --observation tangent")
    torch.set_num_threads(1)
    enable_strict_determinism(0)
    device = torch.device(args.device)
    adapter = HydraulicTransportFeedback()
    spec = _split_specs("water", False)["train"]
    train = generate_synthetic_water_dataset(**spec, dtype=torch.float64).to(device)
    mode = args.observation
    model = NeuralPhysarumV2(3, observation_encoding="bounded",
                             backbone=args.backbone, physprop_mode=args.physprop_mode,
                             pressure="legacy" if mode == "legacy" else "tangent",
                             emergency_offset=adapter.n1_h_min_offset,
                             hydraulic_fault_ratio=adapter.d_fail_ratio if mode == "exact" else None,
                             ).to(device=device, dtype=torch.float64)

    def clock():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    rows = []
    for start in range(0, min(train.batch_size, 3 * args.batch_size), args.batch_size):
        batch = train.slice(slice(start, start + args.batch_size))
        chart = adapter.coordinates(batch)
        model.zero_grad(set_to_none=True)
        started = clock()
        with track_gga_calls() as calls:
            trajectory = rollout(model, chart, batch)
        row = {"inputs_sha256": batch_fingerprint(batch), "graphs": batch.batch_size,
               "rollout_seconds": clock() - started, "anchors": {}, "rollout_gga": calls.to_dict()}
        values = []
        for step in ANCHORS:
            started = clock()
            score = water_score(trajectory.shares[step], chart, batch, adapter)
            elapsed = clock() - started
            value = score["total"]
            if not ((value > 0) & torch.isfinite(value)).all():
                raise FloatingPointError(f"Invalid exact hydraulic objective at T{step}")
            values.append(value)
            row["anchors"][str(step)] = {"score_seconds": elapsed, "objectives": value.tolist(),
                                         "nom_max_deficit": score["nom_max_deficit"].tolist()}
        started = clock()
        anchor_loss(torch.stack(values)).backward()
        row["backward_seconds"] = clock() - started
        gradients = [p.grad for name, p in model.named_parameters()
                     if args.physprop_mode != "monopole" or ".dip_source." not in name]
        if not all(g is not None and torch.isfinite(g).all() for g in gradients):
            raise FloatingPointError("Nonfinite anchor-to-policy gradient")
        for shares in trajectory.shares:
            chart.require_feasible(shares, atol=1e-12)
        row["gradient_norm"] = torch.linalg.vector_norm(torch.stack([g.norm() for g in gradients])).item()
        rows.append(row)
        print(row, flush=True)
    seconds_per_batch = median(row["rollout_seconds"] + row["backward_seconds"]
                               + sum(a["score_seconds"] for a in row["anchors"].values()) for row in rows)
    _write_json(args.output, {"device": str(device), "train_spec": spec, "anchors": list(ANCHORS),
                             "observation": mode, "adapter": asdict(adapter),
                             "backbone": args.backbone, "physprop_mode": args.physprop_mode,
                             "estimated_train_seconds_per_epoch": seconds_per_batch * train.batch_size / args.batch_size,
                             "batches": rows})


if __name__ == "__main__":
    main()

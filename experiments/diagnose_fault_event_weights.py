"""Compare selected attention with fixed weights along its own closed-loop states."""

import argparse
from pathlib import Path

import numpy as np
import torch

from src.determinism import enable_strict_determinism
from src.fault_event_gate import event_covariance
from train_fault_event_gate import EventReadout, SEEDS, SPLITS, check_run
from train_frozen_fault_readout import (
    BATCH_SIZE, EPOCHS, REF_ROOT, HydraulicTransportFeedback, _chunks, _write_json,
    datasets, read_arm, restore, rollout,
)


@torch.no_grad()
def diagnose(root, output):
    device = torch.device("cpu")
    specs = datasets._split_specs("water", False)
    adapter = HydraulicTransportFeedback()
    stats = {}
    for seed in SEEDS:
        enable_strict_determinism(seed)
        path = root / f"attention{seed}"
        run = check_run(path, "attention", seed, mode_names=("active", "muted", "mismatch"), param_count=416)
        original = read_arm(REF_ROOT, "water", seed, EPOCHS)
        if original["checkpoint_sha256"] != run["base_checkpoint_sha256"]:
            raise ValueError("The selected gate and nominal checkpoint differ")
        base = restore(REF_ROOT / f"water{seed}" / f"best_e{EPOCHS}.pt", original, device)
        model = EventReadout(base, "attention").eval()
        model.load_export(torch.load(path / "best.pt", weights_only=True, map_location=device))
        if model.base_sha != run["base_tensor_sha256"]:
            raise ValueError("The selected gate has a different nominal policy")
        stats[str(seed)] = {}
        for split, graphs in SPLITS.items():
            per_step = []

            def capture(_, args):
                events = args[0].fault_events
                _, alpha = event_covariance(events, model.event_gate)
                _, fixed = event_covariance(events)
                _, mismatch = event_covariance(events, model.event_gate, mismatch=True)
                count = events.valid.sum(-1, keepdim=True)
                uniform = events.valid.to(alpha) / count.clamp_min(1)
                tv = lambda a, b: 50 * (a - b).abs().sum(-1)
                per_step.append(torch.stack((tv(alpha, fixed), tv(fixed, uniform),
                                             tv(alpha, mismatch)), dim=-1).tolist())

            batch = datasets.generate_synthetic_water_dataset(**specs[split], dtype=torch.float64)
            handle = model.register_forward_pre_hook(capture)
            try:
                for graph in _chunks(batch, BATCH_SIZE):
                    rollout(model, adapter.coordinates(graph), graph)
            finally:
                handle.remove()
            values = np.asarray([row for step in per_step for row in step])
            if values.shape != (graphs * 15, 3) or not np.isfinite(values).all():
                raise ValueError("Missing or invalid gate weights")
            stats[str(seed)][split] = {key: {
                "states": int(values.shape[0]), "median_pct": float(np.median(values[:, i])),
                "max_pct": float(values[:, i].max())}
                for i, key in enumerate(("learned_vs_fixed", "fixed_vs_uniform", "learned_vs_risk_mismatched"))}
    _write_json(output, stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    diagnose(args.root, args.out)

"""Capture per-step traces for worst sparse linear holdout trajectories."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file
from src.neural_physarum_v2 import NeuralPhysarumV2, rollout
from src.physical_observables import observe, prepare_topology
from experiments.run_neural_physarum_v2 import CHECKPOINTS, TASK, _chart, _load_data
from src.physics import compute_n_minus_1_dissipation, solve_kirchhoff


def _trace(model, graph):
    chart, topology = _chart(graph), prepare_topology(graph)
    trajectory = rollout(model, chart, graph, topology=topology, steps=max(CHECKPOINTS))
    states = []
    valid = graph.edge_mask[0]
    for step, shares in enumerate(trajectory.shares):
        native = chart.to_native(shares)
        solved = solve_kirchhoff(native, graph.lengths, graph.edge_index, graph.demands,
                                  graph.node_mask, graph.edge_mask, compute_resistance=True)
        contingency = compute_n_minus_1_dissipation(
            native, graph.lengths, solved, graph.budget, TASK["gamma"], d_fail_ratio=TASK["fault_ratio"],
            edge_mask=graph.edge_mask, mode=TASK["fault"], weighting=TASK["fault_weighting"],
            edge_index=graph.edge_index, demands=graph.demands, node_mask=graph.node_mask,
        )
        nominal = solved["total_dissipation64"][0]
        n1 = contingency["mean_n1"][0]
        worst = contingency["per_edge_n1"][0]
        observation = observe(shares, chart, graph, topology, perturb=True, encoding=model.observation_encoding)
        action = trajectory.actions[step] if step < len(trajectory.actions) else None
        action_valid = None if action is None else action[0, valid]
        feature = observation.edge[0, valid]
        states.append({
            "step": step,
            "objective": ((1 - TASK["lambda_fail"]) * nominal + TASK["lambda_fail"] * n1).item(),
            "nominal": nominal.item(),
            "mean_n1": n1.item(),
            "worst_fault_edge": int(worst.argmax().item()),
            "worst_fault_objective": worst.max().item(),
            "direct_fault_solves": contingency["fallback_count"],
            "shares": shares[0, valid].tolist(),
            "action": None if action_valid is None else action_valid.tolist(),
            "action_abs_max": None if action_valid is None else action_valid.abs().max().item(),
            "action_saturated_fraction": (
                None if action_valid is None else (action_valid.abs() >= model.max_action * (1 - 1e-6)).double().mean().item()
            ),
            "lower_bound_hits": int((shares[0, valid] <= chart.lower[0, valid] + 1e-8).sum().item()),
            "upper_bound_hits": int((shares[0, valid] >= chart.upper[0, valid] - 1e-8).sum().item()),
            "perturb_feature_quantiles": torch.quantile(
                feature[:, 5:10], feature.new_tensor([0.0, 0.5, 0.9, 1.0]), dim=0
            ).T.tolist(),
        })
    return states


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--per-seed", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.per_seed < 1:
        parser.error("--per-seed must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.set_num_threads(1)
    enable_strict_determinism(73021)
    data = _load_data(device)
    report = {
        "schema": "neural_physarum_v2_sparse_trace_20261208",
        "methodology": "select worst sparse T15 holdout trajectories per seed from frozen evaluations",
        "source_sha256": {
            key: sha256_file(ROOT / key) for key in (
                "src/neural_physarum_v2.py", "src/physical_observables.py",
                "experiments/run_neural_physarum_v2.py", "experiments/diagnose_neural_physarum_v2.py",
            )
        },
        "trajectories": [],
    }
    for seed in range(5):
        protocol_path = args.run_dir / f"seed{seed}" / "protocol.json"
        protocol = json.loads(protocol_path.read_text())
        if protocol["seed"] != seed:
            raise ValueError(f"Seed metadata mismatch at {protocol_path}")
        selected = {}
        for split in ("regression_48", "fresh_iid_48"):
            all_rows = {}
            chosen_fingerprints = set()
            for rung in (2, 3):
                rows = protocol["evaluations"][str(rung)][split]
                sparse = [row for row in rows if row["density"] == "sparse"]
                all_rows[rung] = {row["inputs_sha256"]: row for row in sparse}
                chosen = sorted(sparse, key=lambda row: row["checkpoints"]["15"]["objective"], reverse=True)
                chosen_fingerprints.update(row["inputs_sha256"] for row in chosen[:args.per_seed])
            selected[split] = {
                fingerprint: {rung: all_rows[rung][fingerprint] for rung in (2, 3)}
                for fingerprint in sorted(chosen_fingerprints)
            }
        for rung in (2, 3):
            policy_meta = protocol["models"][str(rung)]
            checkpoint = args.run_dir / f"seed{seed}" / f"rung{rung}" / "best.pt"
            if sha256_file(checkpoint) != policy_meta["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint fingerprint mismatch: {checkpoint}")
            saved = torch.load(checkpoint, map_location=device, weights_only=True)
            if saved["rung"] != rung or saved["seed"] != seed:
                raise ValueError(f"Checkpoint metadata mismatch: {checkpoint}")
            model = NeuralPhysarumV2(
                rung, width=saved["width"], max_action=saved["max_action"],
                observation_encoding=saved.get("observation_encoding", "legacy"),
                pointwise_gru=saved.get("pointwise_gru", False),
                detach_physics_obs=saved.get("detach_physics_obs", False),
            )
            model.load_state_dict(saved["state_dict"])
            model.to(device=device, dtype=torch.float64).eval()
            for split in ("regression_48", "fresh_iid_48"):
                items = {row["inputs_sha256"]: row for row in data[split]}
                for fingerprint, paired_metrics in selected[split].items():
                    metric = paired_metrics[rung]
                    item = items.get(fingerprint)
                    if item is None:
                        raise ValueError("Evaluation graph is absent from its frozen input split")
                    graph = item["graph"]
                    trajectory = _trace(model, graph)
                    for step in CHECKPOINTS:
                        if not math.isclose(trajectory[step]["objective"], metric["checkpoints"][str(step)]["objective"],
                                            rel_tol=1e-6, abs_tol=1e-10):
                            raise ValueError(f"Frozen objective replay mismatch for {fingerprint}")
                    report["trajectories"].append({
                        "seed": seed, "rung": rung, "split": split, "size": metric["size"],
                        "density": metric["density"], "index": metric["index"],
                        "inputs_sha256": metric["inputs_sha256"],
                        "checkpoint_sha256": policy_meta["checkpoint_sha256"],
                        "valid_edge_ids": graph.edge_mask[0].nonzero().flatten().tolist(),
                        "trace": trajectory,
                    })
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp")
    temp.write_text(json.dumps(report, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(args.out)


if __name__ == "__main__":
    main()

"""Replay frozen sparse Rung 3 trajectories and measure material movement."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.run_neural_physarum_v2 import SPLITS, _chart, _load_data, _score, _write_json
from src.determinism import batch_fingerprint, sha256_file
from src.neural_physarum_v2 import NeuralPhysarumV2, rollout


@torch.no_grad()
def inspect(folder, data):
    results = {split: [] for split in SPLITS}
    for seed in range(5):
        run = folder / f"seed{seed}"
        protocol = json.loads((run / "protocol.json").read_text())
        weights = run / "rung3" / "best.pt"
        weight_hash = sha256_file(weights)
        if weight_hash != protocol["models"]["3"]["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint fingerprint mismatch for {weights}")
        saved = torch.load(weights, map_location="cpu", weights_only=True)
        if saved["seed"] != seed or saved["rung"] != 3:
            raise ValueError(f"Checkpoint metadata mismatch for {weights}")
        policy = NeuralPhysarumV2(
            3, width=saved["width"], max_action=saved["max_action"],
            observation_encoding=saved.get("observation_encoding", "legacy"),
            pointwise_gru=saved.get("pointwise_gru", False),
            detach_physics_obs=saved["detach_physics_obs"],
        ).double().eval()
        policy.load_state_dict(saved["state_dict"])
        for split in SPLITS:
            frozen = {row["inputs_sha256"]: row for row in protocol["evaluations"]["3"][split]}
            for item in data[split]:
                if item["density"] != "sparse":
                    continue
                graph, fp = item["graph"], item["inputs_sha256"]
                if batch_fingerprint(graph) != fp:
                    raise ValueError(f"Graph fingerprint mismatch for {split} {fp}")
                chart = _chart(graph)
                trace = rollout(policy, chart, graph, steps=15)
                scores = {}
                for step in (5, 10, 15):
                    score = _score(trace.shares[step], graph, chart)[0].item()
                    archived = frozen[fp]["checkpoints"][str(step)]["objective"]
                    if not math.isclose(score, archived, rel_tol=1e-6, abs_tol=1e-10):
                        raise ValueError(f"Replay objective mismatch for {weights} at {split} T{step}")
                    scores[str(step)] = score
                mask = graph.edge_mask
                states = torch.stack([x[mask] for x in trace.shares])
                actions = torch.stack([a[mask] for a in trace.actions])
                delta = states.diff(dim=0)
                cos = torch.nn.functional.cosine_similarity(delta[9:14], delta[10:15], dim=-1, eps=1e-20)
                lower, upper = chart.lower[mask], chart.upper[mask]
                free = (states > lower + 1e-8) & (states < upper - 1e-8)
                free_actions = [actions[t][free[t] & free[t + 1]] for t in range(10, 15)]
                results[split].append({
                    "seed": seed, "inputs_sha256": fp, "checkpoint_sha256": weight_hash,
                    "size": item["size"], "index": item["index"], "objectives": scores,
                    "late_share_tv": (delta[10:].abs().sum(dim=-1) / 2).tolist(),
                    "late_direction_cosine": cos.tolist(),
                    "late_two_step_share_tv": ((states[12:] - states[10:14]).abs().sum(dim=-1) / 2).tolist(),
                    "late_free_action_span": [
                        float(a.max() - a.min()) if a.numel() > 1 else 0.0 for a in free_actions
                    ],
                    "late_active_set_changes": (free[10:15] != free[11:16]).sum(-1).tolist(),
                })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("legacy", "bounded", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = _load_data(torch.device("cpu"))
    variants = {name: inspect(path, data) for name, path in (("legacy", args.legacy), ("bounded", args.bounded))}
    stats = {}
    for name, splits in variants.items():
        stats[name] = {}
        for split, rows in splits.items():
            relative = np.array([100 * (r["objectives"]["15"] / r["objectives"]["5"] - 1) for r in rows])
            stats[name][split] = {
                "seed_graph_views": len(rows),
                "median_T15_vs_T5_pct": float(np.median(relative)),
                "seed_graph_views_worse_by_over_0_1_pct": int((relative > 0.1).sum()),
                **{f"median_{field}": float(np.median([r[field] for r in rows])) for field in (
                    "late_share_tv", "late_direction_cosine", "late_two_step_share_tv",
                    "late_free_action_span", "late_active_set_changes",
                )},
            }
    _write_json(args.output, {"summary": stats, "trajectories": variants})


if __name__ == "__main__":
    main()

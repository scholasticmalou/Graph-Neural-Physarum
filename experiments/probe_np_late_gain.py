"""Probe late action gain with frozen weights and the same first five states."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.run_neural_physarum_v2 import SPLITS, _chart, _load_data, _score, _write_json
from src.determinism import batch_fingerprint, sha256_file
from src.neural_physarum_v2 import NeuralPhysarumV2, rollout


class LateGainProbe(nn.Module):
    def __init__(self, base, gain):
        super().__init__()
        self.base = base
        self.gain = gain
        self.step = 0
        self.observation_encoding = base.observation_encoding
        self.uses_perturbation = base.uses_perturbation

    def forward(self, *args):
        action, hidden = self.base(*args)
        if self.step >= 5:
            action = self.gain * action
        self.step += 1
        return action, hidden


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bounded", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = _load_data(torch.device("cpu"))
    report = {split: [] for split in SPLITS}
    for seed in range(5):
        lane = args.bounded / f"seed{seed}"
        protocol = json.loads((lane / "protocol.json").read_text())
        weights = lane / "rung3" / "best.pt"
        weight_hash = sha256_file(weights)
        if weight_hash != protocol["models"]["3"]["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash mismatch for {weights}")
        spec = torch.load(weights, map_location="cpu", weights_only=True)
        if spec["seed"] != seed or spec["rung"] != 3 or spec["observation_encoding"] != "bounded":
            raise ValueError(f"Checkpoint metadata mismatch for {weights}")
        base = NeuralPhysarumV2(3, width=spec["width"], max_action=spec["max_action"],
                                observation_encoding="bounded").double().eval()
        base.load_state_dict(spec["state_dict"])
        for split in SPLITS:
            archived = {r["inputs_sha256"]: r for r in protocol["evaluations"]["3"][split]}
            for item in data[split]:
                graph, fp = item["graph"], item["inputs_sha256"]
                if batch_fingerprint(graph) != fp:
                    raise ValueError(f"Graph fingerprint mismatch for {split} {fp}")
                chart = _chart(graph)
                full = rollout(base, chart, graph, steps=15)
                half = rollout(LateGainProbe(base, 0.5), chart, graph, steps=15)
                for a, b in zip(full.shares[:6], half.shares[:6]):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
                value = _score(full.shares[-1], graph, chart)[0].item()
                archived_value = archived[fp]["checkpoints"]["15"]["objective"]
                if not math.isclose(value, archived_value, abs_tol=1e-10, rel_tol=1e-6):
                    raise ValueError(f"T15 replay failed for {split} {fp}")
                row = {k: item[k] for k in ("density", "size", "index", "inputs_sha256")}
                row.update(seed=seed, checkpoint_sha256=weight_hash, objective_T15=value,
                           half_gain_objective_T15=_score(half.shares[-1], graph, chart)[0].item(),
                           objective_T5=_score(full.shares[5], graph, chart)[0].item())
                for label, trace in (("original", full), ("half_gain", half)):
                    motion = [0.5 * (trace.shares[t + 1] - trace.shares[t]).abs().sum().item()
                              for t in range(10, 15)]
                    row[f"{label}_late_share_tv"] = motion
                report[split].append(row)
    summary = {}
    for split, rows in report.items():
        summary[split] = {}
        for density in ("dense", "sparse"):
            strata = [row for row in rows if row["density"] == density]
            changes = [100 * (r["half_gain_objective_T15"] / r["objective_T15"] - 1) for r in strata]
            summary[split][density] = {
                "seed_graph_views": len(strata), "mean_relative_T15_pct": float(np.mean(changes)),
                "median_relative_T15_pct": float(np.median(changes)),
                "fraction_T15_improved": float(np.mean(np.asarray(changes) < 0)),
                "original_late_share_tv": float(np.median([r["original_late_share_tv"] for r in strata])),
                "half_gain_late_share_tv": float(np.median([r["half_gain_late_share_tv"] for r in strata])),
            }
    _write_json(args.output, {"summary": summary, "rows": report})


if __name__ == "__main__":
    main()

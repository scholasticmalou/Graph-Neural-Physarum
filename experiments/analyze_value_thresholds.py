"""Full-horizon threshold sensitivity for delivered graph acceptance."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run_genfp_response_exchange import _chart, _load_data, _read_references, _write_json
from experiments.run_genfp_priority_ranking import LIMIT, FixedLimitPolicy
from experiments.run_genfp_value_exchange import TASK, numerical_score
from src.determinism import batch_fingerprint, enable_strict_determinism
from src.genfp_response_exchange import ResponseExchange, exchange_material
from src.neural_physarum_v2 import uniform_native_shares
from src.physical_observables import observe, prepare_topology

STEPS = 15
ALPHAS = (0.90, 0.95, 0.98, 1.00)
RELATIVE_GAPS = (0.05, 0.02, 0.00)
METHODS = ("ranking", "fixed", "closed_loop")
SPLITS = ("regression_48", "fresh_iid_48")


def load_model(path, device):
    saved = torch.load(path, weights_only=True, map_location=device)
    model = ResponseExchange("summary", width=saved["width"]).to(device)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return FixedLimitPolicy(model)


@torch.no_grad()
def full_trace(graph, chart, topology, policy):
    x = uniform_native_shares(chart)
    history = [numerical_score(x, graph, chart)]
    states = [x]
    for _ in range(STEPS):
        fields = observe(x, chart, graph, topology, perturb=True, encoding="bounded", response_events=True)
        priority, fraction = policy(fields, topology)
        step = exchange_material(x, priority, fraction, chart, limit=LIMIT)
        x = step.shares
        states.append(x)
        history.append(numerical_score(x, graph, chart))
    return history, states


def first_hit(history, target):
    for step, row in enumerate(history):
        if row["objective"] <= target + 1e-10 * history[0]["objective"]:
            return step
    return None


def summarize(rows):
    result = {}
    for split in SPLITS:
        result[split] = {}
        for density in ("dense", "sparse"):
            group = [r for r in rows if r["split"] == split and r["density"] == density]
            result[split][density] = {}
            for method in METHODS:
                entries = [r["methods"][method] for r in group]
                thresholds = {}
                for name in entries[0]["thresholds"]:
                    hits = [x["thresholds"][name] for x in entries]
                    valid = [x for x in hits if x is not None]
                    thresholds[name] = {
                        "hits": len(valid), "total": len(hits),
                        "rate": len(valid) / len(hits),
                        "median_first_hit": float(np.median(valid)) if valid else None,
                    }
                gaps = [100 * (r["methods"][method]["best_objective"] / r["reference"] - 1)
                        for r in group]
                result[split][density][method] = {
                    "thresholds": thresholds,
                    "best_relative_gap_mean_pct": float(np.mean(gaps)),
                    "best_relative_gap_median_pct": float(np.median(gaps)),
                    "best_relative_gap_p90_pct": float(np.quantile(gaps, 0.9)),
                }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    enable_strict_determinism(0)
    device = torch.device(args.device)
    data = _load_data(device)
    _read_references(data["train"], args.references)
    rows = []
    for seed in range(5):
        models = {
            "ranking": load_model(args.prior / "rank" / f"seed{seed}" / "summary.pt", device),
            "fixed": load_model(args.run / f"seed{seed}" / "fixed.pt", device),
            "closed_loop": load_model(args.run / f"seed{seed}" / "closed_loop.pt", device),
        }
        for split in SPLITS:
            references = json.loads((args.prior / "oracle" / f"oracle_{split}.json").read_text())
            for item, reference in zip(data[split], references, strict=True):
                graph = item["graph"]
                digest = batch_fingerprint(graph)
                if digest != item["inputs_sha256"] or digest != reference["inputs_sha256"]:
                    raise ValueError("Frozen graph fingerprint mismatch")
                chart, topology = _chart(graph), prepare_topology(graph)
                initial = numerical_score(uniform_native_shares(chart), graph, chart)
                ref_value = float(reference["horizon"]["15"]["objective"])
                method_rows = {}
                for method, policy in models.items():
                    history, states = full_trace(graph, chart, topology, policy)
                    threshold_values = {}
                    for alpha in ALPHAS:
                        target = initial["objective"] - alpha * max(initial["objective"] - ref_value, 0.0)
                        threshold_values[f"improvement_{alpha:.2f}"] = first_hit(history, target)
                    for gap in RELATIVE_GAPS:
                        threshold_values[f"reference_gap_{gap:.2f}"] = first_hit(history, ref_value * (1 + gap))
                    best_step = min(range(len(history)), key=lambda t: history[t]["objective"])
                    method_rows[method] = {
                        "thresholds": threshold_values,
                        "best_step": best_step,
                        "best_objective": history[best_step]["objective"],
                        "best_nominal": history[best_step]["nominal"],
                        "best_fault_mean": history[best_step]["fault_mean"],
                        "final_objective": history[-1]["objective"],
                    }
                rows.append({"seed": seed, "split": split, "density": item["density"],
                             "size": item["size"], "inputs_sha256": digest,
                             "initial": initial, "reference": ref_value, "methods": method_rows})
        print(f"Completed seed {seed}", flush=True)
    payload = {"steps": STEPS, "alphas": ALPHAS, "relative_gaps": RELATIVE_GAPS,
               "limit": LIMIT, "task": TASK, "rows": rows, "summary": summarize(rows)}
    _write_json(args.out, payload)


if __name__ == "__main__":
    main()

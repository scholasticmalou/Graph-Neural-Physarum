"""Summarize exchange derivatives and finite-step remainders in consistent units."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def graph_metadata(source, target_hashes):
    payload = json.loads(source.read_text(encoding="utf-8"))
    found = defaultdict(set)

    def visit(value):
        if isinstance(value, dict):
            digest = value.get("inputs_sha256")
            if digest in target_hashes and all(k in value for k in ("size", "density", "index")):
                found[digest].add((value["size"], value["density"], value["index"]))
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(payload)
    missing = target_hashes - found.keys()
    ambiguous = {key: values for key, values in found.items() if len(values) != 1}
    if missing or ambiguous:
        raise ValueError(f"Metadata join failed: missing={len(missing)}, ambiguous={len(ambiguous)}")
    result = {key: next(iter(values)) for key, values in found.items()}
    return result, hashlib.sha256(source.read_bytes()).hexdigest()


def summarize(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[(row["split"], row["size"], row["density"], row["anchor"], row["policy"])].append(row)

    table = {}
    for key, group in sorted(buckets.items()):
        state = np.array([r["state_objective"] for r in group], dtype=np.float64)
        next_state = np.array([r["next_objective"] for r in group], dtype=np.float64)
        exact_log = np.array([r["exact_linear_delta"] for r in group], dtype=np.float64)
        actual_log = np.log(next_state / state)
        remainder_log = actual_log - exact_log
        exact_raw = state * exact_log
        actual_raw = next_state - state
        remainder_raw = actual_raw - exact_raw
        volume = np.array([r["total_volume"] for r in group], dtype=np.float64)
        wrong = np.array([r["wrong_way_volume"] for r in group], dtype=np.float64)
        half_norm_sq = np.array([0.5 * r["delta_norm_sq"] for r in group], dtype=np.float64)
        usable = np.abs(exact_log) > 1e-12
        moving = half_norm_sq > 1e-30

        table["|".join(map(str, key))] = {
            "n_transitions": len(group),
            "n_unique_graphs": len({r["inputs_sha256"] for r in group}),
            "state_objective_mean": float(state.mean()),
            "exact_logJ_linear_delta_mean": float(exact_log.mean()),
            "actual_logJ_delta_mean": float(actual_log.mean()),
            "actual_decrease_rate": float(np.mean(actual_log < 0)),
            "exact_first_order_decrease_rate": float(np.mean(exact_log < 0)),
            "uphill_after_predicted_descent_rate": float(np.mean((exact_log < 0) & (actual_log > 0))),
            "logJ_finite_step_remainder_mean": float(remainder_log.mean()),
            "logJ_remainder_over_abs_linear_mean": float(np.mean(remainder_log[usable] / np.abs(exact_log[usable]))) if usable.any() else None,
            "logJ_remainder_over_abs_linear_p90": float(np.quantile(remainder_log[usable] / np.abs(exact_log[usable]), 0.9)) if usable.any() else None,
            "logJ_remainder_over_half_delta_norm_sq_p90": float(np.quantile(remainder_log[moving] / half_norm_sq[moving], 0.9)) if moving.any() else None,
            "rawJ_exact_linear_delta_mean": float(exact_raw.mean()),
            "rawJ_actual_delta_mean": float(actual_raw.mean()),
            "rawJ_finite_step_remainder_mean": float(remainder_raw.mean()),
            "wrong_way_transfer_volume_fraction": float(wrong.sum() / volume.sum()) if volume.sum() else 0.0,
            "exchange_identity_residual_max": float(max(abs(r["identity_residual"]) for r in group)),
        }
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--metadata-source", type=Path, required=True,
                        help="Frozen evaluation JSON containing size/density/index for input fingerprints")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows, metas = [], []
    for seed in range(5):
        payload = json.loads((args.run_dir / f"seed{seed}" / "theory_rows.json").read_text(encoding="utf-8"))
        if payload["seed"] != seed:
            raise ValueError(f"Seed mismatch: expected {seed}, got {payload['seed']}")
        rows.extend(payload["rows"])
        metas.append({k: payload[k] for k in ("task", "limit", "anchors", "source_sha256", "split_sha256")})
    if any(meta != metas[0] for meta in metas[1:]):
        raise ValueError("Theory runs used mismatched protocols, sources or splits")

    expected = 5 * 2 * 48 * 3 * 4
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} policy transitions, got {len(rows)}")
    target_hashes = {r["inputs_sha256"] for r in rows}
    metadata, metadata_sha256 = graph_metadata(args.metadata_source, target_hashes)
    if len(metadata) != 96:
        raise ValueError(f"Expected 96 unique evaluation graphs, found {len(metadata)}")

    for row in rows:
        size, density, index = metadata[row["inputs_sha256"]]
        if (density, index) != (row["density"], row["index"]):
            raise ValueError("Graph metadata does not agree with recorded density/index")
        row["size"] = size
        if row["state_objective"] <= 0 or row["next_objective"] <= 0:
            raise ValueError("Log-objective analysis requires positive state and next objectives")

    keys = [(r["seed"], r["split"], r["inputs_sha256"], r["anchor"], r["policy"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate seed/split/graph/anchor/policy transitions")
    max_residual = max(abs(r["identity_residual"]) for r in rows)
    if max_residual > 1e-9:
        raise ValueError(f"Exchange ledger identity residual too large: {max_residual}")

    out = {
        "protocol": metas[0],
        "n_transitions": len(rows),
        "n_unique_graphs_per_split": 48,
        "n_unique_graph_fingerprints": len(target_hashes),
        "graph_metadata_source": str(args.metadata_source),
        "graph_metadata_source_sha256": metadata_sha256,
        "gradient_coordinate": "grad(log J)",
        "analysis_note": "Finite-step remainders are recomputed in log(J) and raw J coordinates; legacy raw-J remainder fields are not used.",
        "summary": summarize(rows),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} from {len(rows)} paired transitions; max ledger residual={max_residual:.3e}")


if __name__ == "__main__":
    main()

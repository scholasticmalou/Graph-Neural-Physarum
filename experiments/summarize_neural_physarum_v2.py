"""Join frozen linear MVP results and report paired uncertainty over graph families and seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


SPLITS = ("regression_48", "fresh_iid_48")
STEPS = ("5", "10", "15")
CLASSICAL = {"state": "Physarum-MN", "perturb": "Physarum-Perturb-MN"}
NEURAL = {"1": "NP-State", "2": "NP-Perturb", "3": "NP-GNN-GRU"}
HISTORY = {"mirror_unit": "GenFP Unit", "mirror_fixed15": "GenFP Fixed 1.5",
           "dyn7": "Dyn7", "v21_xlse": "Exchange V2.1"}
CONTRASTS = [("Physarum-Perturb-MN", "Physarum-MN"), ("NP-State", "Physarum-MN"),
             ("NP-Perturb", "NP-State"), ("NP-GNN-GRU", "NP-Perturb")]
CONTRASTS += [(name, reference) for name in NEURAL.values()
              for reference in ("Physarum-Perturb-MN", *HISTORY.values())]


def _rows_in_order(rows, fingerprints):
    indexed = {row["inputs_sha256"]: row for row in rows}
    if len(indexed) != len(rows) or len(set(fingerprints)) != len(fingerprints) or set(indexed) != set(fingerprints):
        raise ValueError("Comparison requires identical, unique input fingerprints")
    return [indexed[key] for key in fingerprints]


def _bootstrap(a, b, rows):
    if len(a) != len(b):
        a, b = (np.broadcast_to(x, (max(len(a), len(b)), len(rows))) for x in (a, b))
    rng = np.random.default_rng(712099)
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault((row["size"], row["index"]), []).append(i)
    strata = {}
    for (size, _), indices in groups.items():
        strata.setdefault(size, []).append(indices)
    sampled_graphs = np.concatenate([
        np.asarray(group)[rng.integers(len(group), size=(10000, len(group)))].reshape(10000, -1)
        for group in strata.values()
    ], axis=1)
    seed_samples = rng.integers(len(a), size=(10000, len(a), 1))
    a_boot = a[seed_samples, sampled_graphs[:, None]].mean(1)
    b_boot = b[seed_samples, sampled_graphs[:, None]].mean(1)
    graph_pct = 100 * (a.mean(0) / b.mean(0) - 1)
    rel = 100 * (a_boot / b_boot - 1).mean(1)
    return {"mean_graph_relative_pct": float(graph_pct.mean()),
            "ci95_pct": np.quantile(rel, (0.025, 0.975)).tolist(),
            "graph_wins": int((graph_pct < 0).sum()),
            "per_seed_mean_pct": (100 * (a / b - 1)).mean(-1).tolist(),
            "base_graphs": len(groups), "evaluated_views": len(rows), "seed_pairs": len(a)}


def _array(runs, step, field):
    return np.array([[row["checkpoints"][step][field] for row in run] for run in runs])


def _summarize_split(lanes, classical, archive, split, graph_dims):
    fingerprints = lanes[0]["splits"][split]
    if len(fingerprints) != 48:
        raise ValueError("Expected 48 frozen graph views")
    new = {name: [lane["evaluations"][key][split] for lane in lanes] for key, name in NEURAL.items()}
    new.update({name: [classical["classical_evaluations"][key][split]] for key, name in CLASSICAL.items()})
    old = {name: archive["splits"][split]["raw_runs"][key] for key, name in HISTORY.items()}
    methods = {name: [_rows_in_order(rows, fingerprints) for rows in runs] for name, runs in (new | old).items()}
    template = methods["NP-State"][0]
    for runs in methods.values():
        for rows in runs:
            if any(any(a[k] != b[k] for k in ("size", "density", "index")) for a, b in zip(rows, template)):
                raise ValueError("A graph fingerprint was assigned to different strata")
    summary = {}
    for step in STEPS:
        arrays, stats = {}, {}
        for name, runs in methods.items():
            if step == "10" and name in old:
                continue
            a = _array(runs, step, "objective")
            if not (np.isfinite(a) & (a > 0)).all():
                raise ValueError(f"Invalid objective in {split} {name} T{step}")
            arrays[name] = a
            stats[name] = {
                "mean_objective": float(a.mean()), "median_objective": float(np.median(a)),
                "p90_objective": float(np.percentile(a, 90)), "max_objective": float(a.max()),
                "seeds": len(runs),
            }
            if name in old:
                stats[name].update(
                    mean_accepted_steps=float(_array(runs, step, "actual_step").mean()),
                    mean_trials=float(_array(runs, step, "cum_trials").mean()),
                )
            else:
                direct = _array(runs, step, "scoring_direct_fault_solves")
                solves = _array(runs, step, "adaptation_state_solves") + _array(runs, step, "scoring_nominal_solves")
                stats[name].update(
                    median_wall_ms=float(np.median(_array(runs, step, "elapsed_seconds")) * 1e3),
                    mean_primary_physical_solve_calls=float(solves.mean()),
                    mean_analytical_faults=float(_array(runs, step, "scoring_rank_one_faults").mean()),
                    mean_direct_fault_solve_cases=float(direct.mean()),
                    task_adjoint_solves=0,
                )
                tangent = name in ("NP-Perturb", "NP-GNN-GRU", "Physarum-Perturb-MN")
                adaptation_demand_rhs, adaptation_tangent_rhs = [], []
                scoring_demand_rhs, scoring_resistance_rhs = [], []
                total_rhs = []
                for run in runs:
                    row_demand, row_tangent, row_score_demand, row_resistance, row_total = [], [], [], [], []
                    for row in run:
                        nodes, scenarios = graph_dims[row["inputs_sha256"]]
                        result = row["checkpoints"][step]
                        adapt_calls = result["adaptation_state_solves"]
                        direct_cases = result["scoring_direct_fault_solves"]
                        a_dem = adapt_calls * scenarios
                        a_tan = adapt_calls * nodes if tangent else 0
                        s_dem = (1 + direct_cases) * scenarios
                        s_res = nodes
                        row_demand.append(a_dem)
                        row_tangent.append(a_tan)
                        row_score_demand.append(s_dem)
                        row_resistance.append(s_res)
                        row_total.append(a_dem + a_tan + s_dem + s_res)
                    adaptation_demand_rhs.append(np.mean(row_demand))
                    adaptation_tangent_rhs.append(np.mean(row_tangent))
                    scoring_demand_rhs.append(np.mean(row_score_demand))
                    scoring_resistance_rhs.append(np.mean(row_resistance))
                    total_rhs.append(np.mean(row_total))
                stats[name].update(
                    mean_adaptation_demand_rhs=float(np.mean(adaptation_demand_rhs)),
                    mean_adaptation_tangent_rhs=float(np.mean(adaptation_tangent_rhs)),
                    mean_scoring_demand_rhs=float(np.mean(scoring_demand_rhs)),
                    mean_scoring_resistance_rhs=float(np.mean(scoring_resistance_rhs)),
                    mean_total_matrix_rhs_per_graph=float(np.mean(total_rhs)),
                )
        contrasts = {}
        for a, b in CONTRASTS:
            if a not in arrays or b not in arrays:
                continue
            by_stratum = {}
            for density in ("all", "dense", "sparse"):
                ids = [i for i, row in enumerate(template) if density == "all" or row["density"] == density]
                by_stratum[density] = _bootstrap(arrays[a][:, ids], arrays[b][:, ids], [template[i] for i in ids])
            contrasts[f"{a} vs {b}"] = by_stratum
        summary[step] = {"methods": stats, "comparisons": contrasts}
    return summary


def _markdown(payload):
    lines = [
        "# Neural Physarum v2 linear MVP",
        "",
        "Lower objective is better. Latency includes terminal task scoring and reflects GPU sharing.",
        "Historical T10 cells are omitted because the frozen archive has no T10 evaluations.",
        "",
        "| Split | Method | T5 | T10 | T15 | T15 primary solves | T15 matrix RHS / graph | T15 median ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split, result in payload["splits"].items():
        names = result["15"]["methods"]
        for name, stats in names.items():
            values = []
            for step in STEPS:
                row = result[step]["methods"].get(name)
                values.append(f"{row['mean_objective']:.8g}" if row else "")
            latency = f"{stats['median_wall_ms']:.2f}" if "median_wall_ms" in stats else "archived"
            solve_calls = f"{stats['mean_primary_physical_solve_calls']:.1f}" if "mean_primary_physical_solve_calls" in stats else "archived"
            matrix_rhs = f"{stats['mean_total_matrix_rhs_per_graph']:.1f}" if "mean_total_matrix_rhs_per_graph" in stats else "archived"
            lines.append(f"| {split} | {name} | {' | '.join(values)} | {solve_calls} | {matrix_rhs} | {latency} |")
    lines.extend([
        "",
        f"NP-Perturb T15 tail: regression mean/median/p90/max = "
        f"{payload['splits']['regression_48']['15']['methods']['NP-Perturb']['mean_objective']:.4g}/"
        f"{payload['splits']['regression_48']['15']['methods']['NP-Perturb']['median_objective']:.4g}/"
        f"{payload['splits']['regression_48']['15']['methods']['NP-Perturb']['p90_objective']:.4g}/"
        f"{payload['splits']['regression_48']['15']['methods']['NP-Perturb']['max_objective']:.4g}; fresh_iid mean/median/p90/max = "
        f"{payload['splits']['fresh_iid_48']['15']['methods']['NP-Perturb']['mean_objective']:.4g}/"
        f"{payload['splits']['fresh_iid_48']['15']['methods']['NP-Perturb']['median_objective']:.4g}/"
        f"{payload['splits']['fresh_iid_48']['15']['methods']['NP-Perturb']['p90_objective']:.4g}/"
        f"{payload['splits']['fresh_iid_48']['15']['methods']['NP-Perturb']['max_objective']:.4g}.",
        "",
        "| Split | Method | T15 median | T15 p90 | T15 max |",
        "|---|---|---:|---:|---:|",
    ])
    for split, result in payload["splits"].items():
        for name, stats in result["15"]["methods"].items():
            lines.append(
                f"| {split} | {name} | {stats['median_objective']:.8g} | "
                f"{stats['p90_objective']:.8g} | {stats['max_objective']:.8g} |"
            )
    lines.extend([
        "",
        "| Split | T15 comparison | Mean graph change | Paired CI95 | Graph wins |",
        "|---|---|---:|---:|---:|",
    ])
    for split, result in payload["splits"].items():
        for name, strata in result["15"]["comparisons"].items():
            stats = strata["all"]
            low, high = stats["ci95_pct"]
            lines.append(
                f"| {split} | {name} | {stats['mean_graph_relative_pct']:+.3f}% | "
                f"[{low:+.3f}%, {high:+.3f}%] | {stats['graph_wins']}/{stats['evaluated_views']} |"
            )
    lines.extend([
        "",
        "Confidence intervals resample base graphs within size strata and seeds, preserving paired dense/sparse graph views.",
        "Per-seed checkpoint epochs and solve accounting are in the companion JSON.",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("historical_archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    from experiments.run_neural_physarum_v2 import _load_data

    data = _load_data(torch.device("cpu"))
    graph_dims = {
        row["inputs_sha256"]: (int(row["graph"].node_mask.sum()), int(row["graph"].demands.shape[-1]))
        for split in SPLITS for row in data[split]
    }
    lanes = [json.loads((args.run_dir / f"seed{s}" / "protocol.json").read_text()) for s in range(5)]
    classical = json.loads((args.run_dir / "classical" / "protocol.json").read_text())
    archive = json.loads(args.historical_archive.read_text())
    schema = "neural_physarum_v2_linear_mvp_20261208"
    if any(run["schema"] != schema for run in (*lanes, classical)):
        raise ValueError("Unsupported linear MVP schema")
    if [run["seed"] for run in lanes] != archive["seeds"] or archive["mode"] != "linear-b" or archive["steps"] != 15:
        raise ValueError("Historical scope or paired seed IDs differ")
    for lane in (*lanes, classical):
        if any(lane[k] != lanes[0][k] for k in ("task", "splits", "source_sha256")):
            raise ValueError("Task, split or sources disagree across runs")
    if any(lane["training"] != lanes[0]["training"] for lane in lanes):
        raise ValueError("Training protocols disagree across seeds")
    output = {
        "schema": schema, "task": lanes[0]["task"], "training": lanes[0]["training"],
        "source_sha256": lanes[0]["source_sha256"],
        "historical_archive_sha256": hashlib.sha256(args.historical_archive.read_bytes()).hexdigest(),
        "classical_selection": {name: {k: classical["classical_validation_selection"][key][k]
                                       for k in ("alpha", "mu", "mean_validation_objective")}
                                for key, name in CLASSICAL.items()},
        "best_epochs": {name: [run["models"][key]["best_epoch"] for run in lanes] for key, name in NEURAL.items()},
        "splits": {name: _summarize_split(lanes, classical, archive, name, graph_dims) for name in SPLITS},
    }
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.output.with_suffix(".md").write_text(_markdown(output), encoding="utf-8")


if __name__ == "__main__":
    main()

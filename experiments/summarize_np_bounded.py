"""Pair bounded-observation and mechanism runs with the frozen linear MVP."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.summarize_neural_physarum_v2 import (
    HISTORY, SPLITS, STEPS, _array, _bootstrap, _rows_in_order,
)


def _read_lanes(folder):
    lanes = [json.loads((folder / f"seed{s}" / "protocol.json").read_text()) for s in range(5)]
    if [lane["seed"] for lane in lanes] != list(range(5)):
        raise ValueError(f"Unexpected seed order in {folder}")
    for lane in lanes[1:]:
        for field in ("task", "splits", "training", "source_sha256", "variant"):
            if lane.get(field) != lanes[0].get(field):
                raise ValueError(f"Unpaired seed {field} in {folder}")
    return lanes


def _method_rows(lanes, rung, split, fingerprints):
    return [_rows_in_order(lane["evaluations"][rung][split], fingerprints) for lane in lanes]


def _split(bounded, legacy, project, additional, split):
    fingerprints = legacy[0]["splits"][split]
    methods = {
        f"{name} R{rung}": _method_rows(lanes, rung, split, fingerprints)
        for name, lanes in (("Legacy", legacy), ("Bounded", bounded))
        for rung in ("2", "3")
    }
    methods.update({name: [_rows_in_order(rows, fingerprints) for rows in project["splits"][split]["raw_runs"][key]]
                    for key, name in HISTORY.items()})
    for name, lanes in additional.items():
        methods[name] = _method_rows(lanes, "3", split, fingerprints)
    template = methods["Legacy R2"][0]
    for runs in methods.values():
        for rows in runs:
            if any(any(a[k] != b[k] for k in ("size", "density", "index")) for a, b in zip(rows, template)):
                raise ValueError("A graph fingerprint was assigned to different strata")
    contrasts = [(f"Bounded R{i}", f"Legacy R{i}") for i in (2, 3)]
    contrasts += [(f"Bounded R{i}", method) for i in (2, 3) for method in HISTORY.values()]
    for name, lanes in additional.items():
        comparison = ("Pointwise GRU" if lanes[0]["variant"]["detach_physics_obs"]
                      and lanes[0]["variant"]["pointwise_gru"] else "Bounded R3")
        contrasts.append((name, comparison))
    result = {}
    for step in STEPS:
        arrays = {name: _array(runs, step, "objective") for name, runs in methods.items()
                  if step != "10" or name not in HISTORY.values()}
        if any(not (np.isfinite(values) & (values > 0)).all() for values in arrays.values()):
            raise ValueError(f"Nonfinite or nonpositive objective in {split}, T{step}")
        result[step] = {}
        for density in ("dense", "sparse", "all"):
            ids = [i for i, row in enumerate(template) if density == "all" or row["density"] == density]
            strata = [template[i] for i in ids]
            result[step][density] = {
                "comparisons": {
                    f"{a} vs {b}": _bootstrap(arrays[a][:, ids], arrays[b][:, ids], strata)
                    for a, b in contrasts if a in arrays and b in arrays
                },
                "metrics": {},
            }
            for name, array in arrays.items():
                values = array[:, ids]
                metric = {"median": float(np.median(values)), "max": float(np.max(values))}
                if step == "15" and name not in HISTORY.values():
                    early = _array(methods[name], "5", "objective")[:, ids]
                    metric["t15_worse_than_t5_seed_views"] = int((values > early).sum())
                    metric["t15_worse_than_t5_seed_mean_views"] = int((values.mean(0) > early.mean(0)).sum())
                for field in ("final_centered_action_max", "final_share_tv", "final_lower_bound_hits",
                              "adaptation_state_solves", "scoring_direct_fault_solves", "scenarios_per_state"):
                    if field in methods[name][0][0]["checkpoints"][step]:
                        metric[f"median_{field}"] = float(np.median(_array(methods[name], step, field)[:, ids]))
                result[step][density]["metrics"][name] = metric
    return result


def _report(payload):
    lines = [
        "# Neural Physarum bounded observations",
        "",
        "Paired graph-relative objective change. Lower is better. The two splits are development evidence.",
        "",
        "| Split | Density | Step | Comparison | Relative change | Paired CI95 | Graph wins |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for split, result in payload["splits"].items():
        for step, by_density in result.items():
            for density in ("dense", "sparse"):
                for label, stats in by_density[density]["comparisons"].items():
                    keep = ("vs Legacy" in label or label.startswith(("Pointwise", "Detached"))
                            or label in ("Bounded R3 vs Dyn7", "Bounded R3 vs Exchange V2.1",
                                         "Bounded R3 vs GenFP Fixed 1.5"))
                    if keep:
                        low, high = stats["ci95_pct"]
                        lines.append(f"| {split} | {density} | {step} | {label} | "
                                     f"{stats['mean_graph_relative_pct']:+.3f}% | "
                                     f"[{low:+.3f}%, {high:+.3f}%] | "
                                     f"{stats['graph_wins']}/{stats['evaluated_views']} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bounded", "legacy", "project", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--pointwise", type=Path)
    parser.add_argument("--detached", type=Path)
    args = parser.parse_args()
    bounded, legacy = _read_lanes(args.bounded), _read_lanes(args.legacy)
    additional = {name: _read_lanes(path)
                  for name, path in (("Pointwise GRU", args.pointwise), ("Detached", args.detached)) if path}
    for lanes in (bounded, *additional.values()):
        if any(lanes[0][field] != legacy[0][field] for field in ("task", "splits", "training")):
            raise ValueError("Task, inputs or training budget differ from the frozen control")
    project = json.loads(args.project.read_text())
    if project["mode"] != "linear-b" or project["steps"] != 15 or project["seeds"] != list(range(5)):
        raise ValueError("Project-control archive differs from the frozen protocol")
    methods = {"Bounded": bounded, "Legacy": legacy, **additional}
    payload = {
        "task": legacy[0]["task"],
        "variants": {name: lanes[0].get("variant") for name, lanes in methods.items()},
        "selection_t15": {name: {rung: [lane["models"][rung]["selection_objective_t15"] for lane in lanes]
                                 for rung in lanes[0]["models"]} for name, lanes in methods.items()},
        "splits": {split: _split(bounded, legacy, project, additional, split) for split in SPLITS},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.output.with_suffix(".md").write_text(_report(payload), encoding="utf-8")


if __name__ == "__main__":
    main()

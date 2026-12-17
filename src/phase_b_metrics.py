"""Paired fixed-budget Phase B validation; topologies are the bootstrap units."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np


def summarize_pairs(pairs, *, water: bool, boot_reps: int = 10_000, seed: int = 0) -> dict:
    """pairs: (graph_id, seed, repeat, shared_result, tuned_result), same frozen budget."""
    if boot_reps < 1:
        raise ValueError("Expected a positive bootstrap repeat count")
    delta_by_graph, feasible_by_graph = defaultdict(list), defaultdict(list)
    seen, budgets = set(), {}
    count = 0
    for graph, train_seed, repeat, shared, tuned in pairs:
        key = graph, train_seed, repeat
        if key in seen:
            raise ValueError(f"Duplicate paired timing record: {key}")
        seen.add(key)
        budget = tuned["budget_ms"]
        if not math.isfinite(budget) or budget <= 0 or shared["budget_ms"] != budget:
            raise ValueError("Expected one positive frozen budget per pair")
        if budgets.setdefault(graph, budget) != budget:
            raise ValueError("Validation budget changed between repeats of the same graph")
        if shared["feas_tol_m"] != 0.0 or tuned["feas_tol_m"] != 0.0:
            raise ValueError("Phase B internal validation requires zero feasibility slack")
        left, right = shared["delivered_feasible"], tuned["delivered_feasible"]
        if not water and not (left and right):
            raise ValueError("Missing qualifying linear design")
        feasible_by_graph[graph].append((left, right))
        if not (left and right):
            continue
        a, b = shared["delivered_total"], tuned["delivered_total"]
        if not math.isfinite(a) or not math.isfinite(b) or b <= 0.0:
            raise ValueError("Relative objective requires finite scores and a positive tuned reference")
        delta_by_graph[graph].append(100.0 * (a / b - 1.0))
        count += 1

    if not seen:
        raise ValueError("No Phase B validation pairs")
    feasible = np.array([np.mean(v, axis=0) for v in feasible_by_graph.values()]).mean(axis=0)
    effects = np.array([np.mean(v) for v in delta_by_graph.values()])
    interval = None
    if len(effects) >= 2:
        rng = np.random.default_rng(seed)
        samples = rng.integers(0, len(effects), size=(boot_reps, len(effects)))
        interval = np.quantile(effects[samples].mean(axis=1), [0.025, 0.975]).tolist()
    return {
        "water": water, "pairs": len(seen), "eligible_pairs": count, "coverage": count / len(seen),
        "graphs": len(feasible_by_graph), "eligible_graphs": len(effects),
        "shared_feasible_rate": float(feasible[0]), "tuned_feasible_rate": float(feasible[1]),
        "mean_graph_change_pct": float(effects.mean()) if len(effects) else None,
        "graph_paired_ci95_pct": interval,
    }


def phase_b_gate(linear: dict, water: dict) -> dict:
    if linear["water"] or not water["water"]:
        raise ValueError("Expected one linear and one water summary")
    summaries = (linear, water)
    no_regression = all(x["mean_graph_change_pct"] is not None and x["mean_graph_change_pct"] <= 0.5 for x in summaries)
    feasibility = water["shared_feasible_rate"] >= water["tuned_feasible_rate"]
    meaningful_improvement = any(x["mean_graph_change_pct"] is not None and x["mean_graph_change_pct"] <= -1.0
                                 and x["graph_paired_ci95_pct"] is not None and x["graph_paired_ci95_pct"][1] < 0
                                 for x in summaries)
    return dict(no_regression=no_regression, water_feasible_rate=feasibility,
                meaningful_improvement=meaningful_improvement, passed=no_regression and feasibility and meaningful_improvement)

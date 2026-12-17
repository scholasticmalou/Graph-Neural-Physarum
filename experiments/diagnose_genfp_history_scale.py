"""Factor a frozen GenFP history policy on independent sparse validation graphs."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import run_genfp as runner
from src.genfp_rollout import run_genfp
from src.material_cuda import cuda_material_mirror_step
from src.transport_cuda import PreparedCudaLinearFeedback


SPECS = (("small", 18, 24, 612061), ("large", 48, 52, 612062))
COUNT = 12
SPARSE_SEED = 612063
SEEDS = tuple(range(5))
MODES = ("unit", "full", "global_only", "relative_only")


def sparse_view(batch, index):
    """Random spanning tree plus a fixed number of original edges."""
    if batch.batch_size != 1 or batch.edge_index.device.type != "cpu":
        raise ValueError("Topology preparation takes one CPU graph")
    nodes = batch.node_mask[0].nonzero().flatten().tolist()
    edges = batch.edge_mask[0].nonzero().flatten().numpy()
    target = 3 * len(nodes) // 2
    if len(edges) < target:
        raise ValueError("Dense parent has too few edges for the frozen target")
    order = np.random.default_rng(np.random.SeedSequence([SPARSE_SEED, index])).permutation(edges)
    parent = {v: v for v in nodes}

    def root(v):
        while parent[v] != v:
            v = parent[v]
        return v

    chosen, other = [], []
    for edge in order:
        u, v = (root(n) for n in batch.edge_index[0, :, int(edge)].tolist())
        if u != v:
            parent[v] = u
            chosen.append(int(edge))
        else:
            other.append(int(edge))
    if len(chosen) != len(nodes) - 1:
        raise ValueError("Parent graph is not connected")
    mask = torch.zeros_like(batch.edge_mask)
    mask[0, chosen + other[:target - len(chosen)]] = True
    return replace(batch, edge_mask=mask)


def multiplier_factors(raw, mask):
    safe = torch.where(mask, raw, 1.0)
    log_s = safe.log()
    count = mask.sum(-1, keepdim=True)
    center = log_s.sum(-1, keepdim=True) / count
    global_scale = center.exp()
    relative = torch.where(mask, safe / global_scale, 1.0)
    dispersion = (torch.where(mask, log_s - center, 0.0).square().sum(-1, keepdim=True) / count).sqrt()
    return global_scale, relative, center, dispersion


def evaluate(graph, adapter, shares, model, mode):
    observed = []
    policy = None
    if mode != "unit":
        raw_policy = model.bind_rollout()

        def policy(chart, x, feedback):
            raw = raw_policy(chart, x, feedback)
            mask = chart.edge_mask
            factor, relative, log_factor, spread = multiplier_factors(raw, mask)
            observed.append(torch.stack((log_factor.reshape(()), spread.reshape(()))))
            if mode == "global_only":
                return torch.where(mask, factor, 1.0)
            if mode == "relative_only":
                return relative
            return raw

    result = run_genfp(
        adapter, graph, shares, steps=15, response_policy=policy, candidate_solver=cuda_material_mirror_step,
    )
    total = result.last.feedback.objective.item()
    if not math.isfinite(total) or total <= 0 or not result.last.feedback.service_feasible.item():
        raise ValueError("Invalid terminal physical score")
    return {
        "total": total,
        "initial_total": result.initial.feedback.objective.item(),
        "tries": [r.trials for r in result.trace],
        "statuses": [r.status for r in result.trace],
        "failures": sum(r.failures for r in result.trace),
        "applied_history": torch.stack(observed).cpu().tolist() if observed else [],
    }


@torch.no_grad()
def run(weight_root, index, shards):
    kwargs = SimpleNamespace(domain="linear", smoke=False, steps=15, edge_history=True, fast_cuda=True)
    protocol = runner._protocol(kwargs, runner.LinearTransportFeedback())
    source = runner._source_hashes(protocol)
    models, weights = [], []
    for seed in SEEDS:
        file = weight_root / "runs" / f"seed{seed}" / "edge_policy.pt"
        model, saved = runner._checkpoint_model(file, protocol, source, torch.device("cuda"))
        if saved["seed"] != seed:
            raise ValueError(f"Unexpected seed in {file}")
        models.append(model)
        weights.append(runner.sha256_file(file))
    settings = runner.enable_strict_determinism(0)
    items = []
    for size, lo, hi, seed in SPECS:
        batch = runner.generate_delaunay_dataset(
            COUNT, lo, hi, regime="multicommodity_fullcover", seed=seed, dtype=runner.DTYPE,
            num_scenarios=16 if size == "small" else runner.recommended_fullcover_scenarios(hi),
        )
        for local, parent in enumerate(runner._graphs(batch)):
            if local % shards != index:
                continue
            ordinal = local + (COUNT if size == "large" else 0)
            views = (("dense", parent), ("sparse", sparse_view(parent, ordinal)))
            for density, view in views:
                graph = view.to("cuda")
                adapter = PreparedCudaLinearFeedback(batch=graph)
                shares = runner._initial(adapter, graph)
                rows = {"unit": [evaluate(graph, adapter, shares, None, "unit")]}
                for mode in MODES[1:]:
                    rows[mode] = [evaluate(graph, adapter, shares, model, mode) for model in models]
                items.append({
                    "size": size, "density": density, "index": local, "nodes": int(view.node_mask.sum()),
                    "edges": int(view.edge_mask.sum()), "inputs_sha256": runner.batch_fingerprint(view),
                    "rows": rows,
                })
            print(f"validated {size}/{local}: dense and sparse", flush=True)
    return {
        "shard": index, "shards": shards, "weights_sha256": weights, "source_sha256": source,
        "diagnostic_sha256": runner.sha256_file(__file__),
        "determinism": settings, "items": items,
    }


def _paired(a, b, sizes):
    """Paired bootstrap across seeds and within each fixed size stratum."""
    rng = np.random.default_rng(612064)
    n = 10000
    seed_samples = rng.integers(0, len(SEEDS), size=(n, len(SEEDS)))
    indices = [np.flatnonzero(sizes == size) for size in sorted(set(sizes))]
    graph_samples = np.concatenate([rng.choice(group, size=(n, len(group))) for group in indices], axis=1)
    a_samples = a[seed_samples[:, :, None], graph_samples[:, None, :]].mean(1)
    b_samples = b[seed_samples[:, :, None], graph_samples[:, None, :]].mean(1)
    intervals = np.quantile((100 * (a_samples / b_samples - 1)).mean(-1), [0.025, 0.975])
    per_graph = 100 * (a.mean(0) / b.mean(0) - 1)
    return {
        "mean_relative_objective_pct": float(per_graph.mean()),
        "graph_seed_bootstrap95_pct": intervals.tolist(), "graph_wins": int((per_graph < 0).sum()),
        "per_seed_mean_pct": (100 * (a / b - 1)).mean(-1).tolist(),
    }


def summarize(items):
    objective, metrics = {}, {}
    sizes = np.array([item["size"] for item in items])
    for mode in MODES:
        rows = [(item["rows"][mode] * len(SEEDS) if mode == "unit" else item["rows"][mode]) for item in items]
        objective[mode] = np.asarray([[r["total"] for r in row] for row in rows]).T
        trials = [sum(r["tries"]) for row in rows for r in row]
        extra = [sum(max(0, t - 1) for t in r["tries"]) for row in rows for r in row]
        first = [math.exp(r["applied_history"][0][0]) for row in rows for r in row if r["applied_history"]]
        metrics[mode] = {
            "mean_trials": float(np.mean(trials)), "mean_extra_trials": float(np.mean(extra)),
            "mean_accepted": float(np.mean([r["statuses"].count("accepted") for row in rows for r in row])),
            "failure_count": sum(r["failures"] for row in rows for r in row),
            "median_first_raw_global_scale": float(np.median(first)) if first else None,
        }
    comparisons = {}
    for a, b in (
        ("full", "unit"), ("global_only", "unit"), ("relative_only", "unit"),
        ("global_only", "full"), ("relative_only", "full"),
    ):
        comparisons[f"{a}_vs_{b}"] = _paired(objective[a], objective[b], sizes)
    return {"graphs": len(items), "methods": metrics, "comparisons": comparisons}


def collect(paths):
    blocks = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if sorted(b["shard"] for b in blocks) != list(range(len(blocks))) or any(b["shards"] != len(blocks) for b in blocks):
        raise ValueError("Incomplete or duplicate shards")
    for field in ("weights_sha256", "source_sha256", "diagnostic_sha256"):
        if any(b[field] != blocks[0][field] for b in blocks):
            raise ValueError(f"Reports disagree on {field}")
    items = sorted((row for b in blocks for row in b["items"]), key=lambda row: (row["density"], row["size"], row["index"]))
    expected = {(size, density, idx) for size, *_ in SPECS for density in ("dense", "sparse") for idx in range(COUNT)}
    if {(r["size"], r["density"], r["index"]) for r in items} != expected or len(items) != len(expected):
        raise ValueError("Incomplete or duplicated validation graphs")
    return {
        "weights_sha256": blocks[0]["weights_sha256"], "source_sha256": blocks[0]["source_sha256"],
        "diagnostic_sha256": blocks[0]["diagnostic_sha256"], "settings": [b["determinism"] for b in blocks],
        "summary": {
            density: {
                size: summarize([r for r in items if r["density"] == density and (size == "all" or r["size"] == size)])
                for size in ("all", "small", "large")
            } for density in ("dense", "sparse")
        },
        "items": items,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--collect", nargs="+", type=Path)
    parser.add_argument("--weight-root", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.collect:
        result = collect(args.collect)
        print(json.dumps(result["summary"], indent=2), flush=True)
    else:
        if args.weight_root is None or not 0 <= args.shard < args.shards:
            parser.error("A weight root and valid shard are required")
        result = run(args.weight_root, args.shard, args.shards)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()

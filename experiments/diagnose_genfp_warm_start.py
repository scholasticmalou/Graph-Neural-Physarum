"""Compare a frozen one-level backtracking warm start with the cold schedule."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import run_genfp as runner
from diagnose_genfp_history_scale import COUNT, SEEDS, SPECS, _paired, sparse_view
from src.genfp_rollout import run_genfp
from src.material_cuda import cuda_material_mirror_step
from src.transport_cuda import PreparedCudaLinearFeedback


INDEPENDENT = (("small", 18, 24, 612071), ("large", 48, 52, 612072))
NEW_COUNT = 8
REFERENCE_SHA256 = "b414f3170bdd3357a0bf2edd0b5162ebc9cfc5cf2109c3d7b3d4bae7284a1fa7"
QUALITY_LIMIT = {"dense": 0.25, "sparse": 0.15}


def _models(weight_root, archive):
    args = SimpleNamespace(domain="linear", smoke=False, steps=15, edge_history=True, fast_cuda=True)
    protocol = runner._protocol(args, runner.LinearTransportFeedback())
    source = runner._source_hashes(protocol)
    frozen = {name: runner.sha256_file(weight_root / "src" / f"{name}.py") for name in source}
    if frozen != archive["source_sha256"] or any(source[k] != frozen[k] for k in source if k != "genfp_rollout"):
        raise ValueError("Unexpected change in the frozen weights' source or deployed physics")
    models, hashes = [], []
    for seed in SEEDS:
        path = weight_root / "runs" / f"seed{seed}" / "edge_policy.pt"
        model, saved = runner._checkpoint_model(path, protocol, frozen, torch.device("cuda"))
        if saved["seed"] != seed:
            raise ValueError("Wrong seed in history checkpoint")
        models.append(model)
        hashes.append(runner.sha256_file(path))
    if hashes != archive["weights_sha256"]:
        raise ValueError("Weights differ from the original diagnostic")
    return models, hashes, source


def _rollout(graph, adapter, initial, model, warm):
    result = run_genfp(
        adapter, graph, initial, steps=15, response_policy=None if model is None else model.bind_rollout(),
        candidate_solver=cuda_material_mirror_step, warm_start=warm,
    )
    score = result.last.feedback.objective.item()
    if not math.isfinite(score) or score <= 0 or not result.last.feedback.service_feasible.item():
        raise ValueError("Invalid terminal physical score")
    return {
        "total": score,
        "initial_total": result.initial.feedback.objective.item(),
        "tries": [row.trials for row in result.trace],
        "statuses": [row.status for row in result.trace],
        "failures": sum(row.failures for row in result.trace),
    }


def _old_rows(saved):
    fields = ("total", "initial_total", "tries", "statuses", "failures")
    return [{k: r[k] for k in fields} for r in saved]


@torch.no_grad()
def run(weight_root, reference, shard, shards):
    if runner.sha256_file(reference) != REFERENCE_SHA256:
        raise ValueError("Reference archive fingerprint mismatch")
    archive = json.loads(reference.read_text(encoding="utf-8"))
    settings = runner.enable_strict_determinism(0)
    models, weights, source = _models(weight_root, archive)
    cached = {(r["size"], r["density"], r["index"]): r for r in archive["items"]}
    items = []
    for panel, specs, count, offset in (("reuse", SPECS, COUNT, 0), ("independent", INDEPENDENT, NEW_COUNT, 1000)):
        for size, low, high, seed in specs:
            batch = runner.generate_delaunay_dataset(
                count, low, high, seed=seed, dtype=runner.DTYPE, regime="multicommodity_fullcover",
                num_scenarios=16 if size == "small" else runner.recommended_fullcover_scenarios(high),
            )
            for idx, parent in enumerate(runner._graphs(batch)):
                if idx % shards != shard:
                    continue
                ordinal = idx + (count if size == "large" else 0) + offset
                for density, view in (("dense", parent), ("sparse", sparse_view(parent, ordinal))):
                    fp = runner.batch_fingerprint(view)
                    graph = view.to("cuda")
                    adapter = PreparedCudaLinearFeedback(batch=graph)
                    initial = runner._initial(adapter, graph)
                    if panel == "reuse":
                        saved = cached[size, density, idx]
                        if fp != saved["inputs_sha256"]:
                            raise ValueError(f"Graph fingerprint changed for {size}/{density}/{idx}")
                        cold = _old_rows(saved["rows"]["full"])
                        unit = _old_rows(saved["rows"]["unit"])
                    else:
                        cold = [_rollout(graph, adapter, initial, m, False) for m in models]
                        unit = [_rollout(graph, adapter, initial, None, False)]
                    warm = [_rollout(graph, adapter, initial, m, True) for m in models]
                    for a, b in zip(cold, warm, strict=True):
                        if not math.isclose(a["initial_total"], b["initial_total"], rel_tol=1e-10):
                            raise ValueError("Warm start changed the initial physical design")
                    items.append({
                        "panel": panel, "size": size, "density": density, "index": idx, "inputs_sha256": fp,
                        "cold": cold, "warm": warm, "unit": unit,
                    })
                print(f"{panel} {size}/{idx}: dense and sparse", flush=True)
    return {
        "shard": shard, "shards": shards, "items": items, "settings": settings,
        "weights_sha256": weights, "source_sha256": source, "reference_sha256": REFERENCE_SHA256,
        "diagnostic_sha256": runner.sha256_file(__file__),
    }


def summarize(items):
    sizes = np.asarray([row["size"] for row in items])

    def scores(mode):
        return np.asarray([
            [r["total"] for r in (item[mode] * len(SEEDS) if mode == "unit" else item[mode])] for item in items
        ]).T

    def mean_trials(mode):
        return float(np.mean([sum(r["tries"]) for item in items for r in item[mode]]))

    a, b, unit = (scores(mode) for mode in ("warm", "cold", "unit"))
    cold_trials, warm_trials = mean_trials("cold"), mean_trials("warm")
    fewer, failures = 0, 0
    for item in items:
        for cold, warm in zip(item["cold"], item["warm"], strict=True):
            fewer += warm["statuses"].count("accepted") < cold["statuses"].count("accepted")
            failures += max(0, warm["failures"] - cold["failures"])
    comparison = {
        "graphs": len(items), "mean_trials": {"unit": mean_trials("unit"), "cold": cold_trials, "warm": warm_trials},
        "trial_reduction_pct": 100 * (1 - warm_trials / cold_trials),
        "warm_vs_cold": _paired(a, b, sizes), "warm_vs_unit": _paired(a, unit, sizes), "cold_vs_unit": _paired(b, unit, sizes),
        "fewer_accepted_runs": fewer, "added_failures": failures,
    }
    return comparison


def collect(paths):
    blocks = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    if sorted(b["shard"] for b in blocks) != list(range(len(blocks))) or any(b["shards"] != len(blocks) for b in blocks):
        raise ValueError("Incomplete or duplicate shards")
    fields = ("weights_sha256", "source_sha256", "reference_sha256", "diagnostic_sha256")
    if any(b[field] != blocks[0][field] for field in fields for b in blocks):
        raise ValueError("Shards used different code, weights, or reference")
    items = [r for b in blocks for r in b["items"]]
    expected = {
        (panel, density, size, i)
        for panel, count in (("reuse", COUNT), ("independent", NEW_COUNT))
        for density in ("dense", "sparse") for size in ("small", "large") for i in range(count)
    }
    if len(items) != len(expected) or {(r["panel"], r["density"], r["size"], r["index"]) for r in items} != expected:
        raise ValueError("Incomplete or duplicate graph records")
    summary = {
        panel: {
            density: {
                size: summarize([
                    r for r in items if r["panel"] == panel and r["density"] == density
                    and (size == "all" or r["size"] == size)
                ]) for size in ("all", "small", "large")
            } for density in ("dense", "sparse")
        } for panel in ("reuse", "independent")
    }
    gates = {}
    for density, limit in QUALITY_LIMIT.items():
        group = summary["independent"][density]["all"]
        gates[density] = {
            "quality": group["warm_vs_cold"]["graph_seed_bootstrap95_pct"][1] <= limit,
            "no_new_failure_or_early_stop": not (group["fewer_accepted_runs"] or group["added_failures"]),
        }
        if density == "sparse":
            gates[density]["trial_reduction"] = group["trial_reduction_pct"] >= 20.0
    return {
        **{field: blocks[0][field] for field in fields}, "summary": summary, "gates": gates,
        "passed": all(passed for group in gates.values() for passed in group), "items": items,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--collect", nargs="+", type=Path)
    parser.add_argument("--weight-root", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.collect:
        result = collect(args.collect)
        print(json.dumps({"passed": result["passed"], "gates": result["gates"], "summary": result["summary"]}, indent=2))
    else:
        if args.weight_root is None or args.reference is None or not 0 <= args.shard < args.shards:
            parser.error("A weight root, reference archive, and valid shard are required")
        result = run(args.weight_root, args.reference, args.shard, args.shards)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()

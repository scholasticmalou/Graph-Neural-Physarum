"""Evaluate warm-start history checkpoints on the frozen Suite A main table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import run_genfp as runner
from audit_genfp_linear import SPLIT_NAMES, read_archives
from diagnose_genfp_history_scale import SEEDS, _paired
from diagnose_genfp_warm_start import REFERENCE_SHA256, _models
from src.genfp_rollout import run_genfp
from src.material_cuda import cuda_material_mirror_step
from src.transport_cuda import PreparedCudaLinearFeedback


SUITES = ("sndlib", "ieee", "tokyo")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _cold_results(weight_root, hashes):
    rows = {}
    for group in ("synthetic", *SUITES):
        reports = []
        for seed in SEEDS:
            folder = weight_root / ("runs" if group == "synthetic" else "transfer")
            path = folder / (f"seed{seed}" if group == "synthetic" else f"{group}_s{seed}") / "metrics.json"
            saved = _read(path)
            if (saved["checkpoint_seed"], saved["checkpoint_sha256"], saved["suite"]) != (seed, hashes[seed], group):
                raise ValueError(f"Incorrect frozen cold report: {path}")
            if saved["protocol"]["steps"] != 15 or saved["protocol"]["smoke"]:
                raise ValueError(f"Wrong evaluation budget in {path}")
            reports.append(saved["evaluation"])
        rows[group] = reports
    return rows


def _groups():
    for split, spec in runner._split_specs("linear", False).items():
        if split in SPLIT_NAMES:
            graph = runner.generate_delaunay_dataset(**spec, dtype=runner.DTYPE)
            yield "synthetic", split, graph
    for suite in SUITES:
        for name in runner.CASES[suite]:
            graph, _ = runner._real_case(suite, name, runner.LinearTransportFeedback(), torch.device("cpu"))
            yield suite, name, graph


@torch.no_grad()
def evaluate(weight_root, reference, shard, shards):
    if runner.sha256_file(reference) != REFERENCE_SHA256:
        raise ValueError("Diagnostic reference SHA-256 changed")
    settings = runner.enable_strict_determinism(0)
    models, hashes, source = _models(weight_root, _read(reference))
    cold = _cold_results(weight_root, hashes)
    ordinal = 0
    records = []
    for group, split, pool in _groups():
        fp = runner.batch_fingerprint(pool)
        prior = [report[split] for report in cold[group]]
        if any(item["input_sha256"] != fp or len(item["methods"]["neural"]) != pool.batch_size for item in prior):
            raise ValueError(f"Frozen inputs differ for {group}/{split}")
        for idx, graph_cpu in enumerate(runner._graphs(pool)):
            selected = ordinal % shards == shard
            ordinal += 1
            if not selected:
                continue
            graph = graph_cpu.to("cuda")
            adapter = PreparedCudaLinearFeedback(batch=graph)
            initial = runner._initial(adapter, graph)
            chart = adapter.coordinates(graph)
            rows = []
            for seed, model in enumerate(models):
                result = run_genfp(
                    adapter, graph, initial, steps=15, response_policy=model.bind_rollout(),
                    candidate_solver=cuda_material_mirror_step, warm_start=True,
                )
                physical = result.last.feedback
                chart.require_feasible(chart.to_shares(physical.native_design), atol=1e-10)
                if not physical.service_feasible.item():
                    raise ValueError(f"No feasible linear output: {group}/{split}/{idx}/seed{seed}")
                old = prior[seed]["methods"]["neural"][idx]
                rows.append({
                    "seed": seed, "warm_total": physical.objective.item(), "cold_total": old["last"]["scores"]["total"],
                    "warm_trials": sum(step.trials for step in result.trace), "cold_trials": sum(step["trials"] for step in old["trace"]),
                    "warm_accepted": sum(step.status == "accepted" for step in result.trace),
                    "cold_accepted": sum(step["status"] == "accepted" for step in old["trace"]),
                    "warm_failures": sum(step.failures for step in result.trace), "cold_failures": sum(step["failures"] for step in old["trace"]),
                })
            records.append({"group": group, "key": split, "idx": idx, "inputs_sha256": fp, "rows": rows})
            print(f"compared {group}/{split}/{idx}", flush=True)
    return {"shards": shards, "shard": shard, "weights_sha256": hashes, "source_sha256": source,
            "runner_sha256": runner.sha256_file(__file__), "determinism": settings, "records": records}


def collect(paths, control, weight_root):
    reports = [_read(path) for path in paths]
    if sorted(r["shard"] for r in reports) != list(range(len(paths))) or any(r["shards"] != len(paths) for r in reports):
        raise ValueError("Missing or duplicate shards")
    info = {field: reports[0][field] for field in ("weights_sha256", "source_sha256", "runner_sha256")}
    if any(r[k] != v for r in reports for k, v in info.items()):
        raise ValueError("Shards disagree on provenance")
    base = _read(control / "linear_final.json")
    archives, hashes = read_archives(control / "frozen" / "outputs")
    if base["archive_sha256"] != hashes or not base["complete"]:
        raise ValueError("Frozen reference does not match the original linear audit")
    history_synth = _read(weight_root / "history_comparison.json")
    history_real = _read(weight_root / "history_transfer_comparison.json")
    rows = [r for report in reports for r in report["records"]]
    indices = {(r["group"], r["key"], r["idx"]): r["rows"] for r in rows}
    expected = set()
    summary = {}

    def record(label, keys, refs, control_row, recorded_cold):
        packs = [indices[key] for key in keys]
        if any([r["seed"] for r in pack] != list(SEEDS) for pack in packs):
            raise ValueError("Unexpected seed coverage")
        expected.update(keys)
        warm, cold = (np.asarray([[r[f"{method}_total"] for r in pack] for pack in packs]).T for method in ("warm", "cold"))
        ref = np.asarray(refs)
        if any(not np.all(np.isfinite(v) & (v > 0)) for v in (warm, cold, ref)):
            raise ValueError("Invalid objective in comparative statistics")
        g0, g1 = (100 * (x / ref - 1).mean(axis=1) for x in (cold, warm))
        np.testing.assert_allclose(g0.mean(), recorded_cold, atol=1e-9, rtol=0)
        tries = {method: float(np.mean([r[f"{method}_trials"] for pack in packs for r in pack])) for method in ("cold", "warm")}
        summary[label] = {
            "graphs": len(packs), **control_row["archive_gap_pct"],
            "unit": control_row["new"]["unit"]["gap_pct"], "no_history": control_row["new"]["neural"]["gap_pct"],
            "history_cold": float(g0.mean()), "history_warm": float(g1.mean()), "warm_per_seed": g1.tolist(),
            "warm_vs_cold": _paired(warm, cold, np.asarray([label] * len(packs))),
            "mean_trials": tries, "trial_reduction_pct": 100 * (1 - tries["warm"] / tries["cold"]),
            "fewer_accepted_runs": sum(r["warm_accepted"] < r["cold_accepted"] for pack in packs for r in pack),
            "additional_failed_solves": sum(max(0, r["warm_failures"] - r["cold_failures"]) for pack in packs for r in pack),
        }

    for split, label in SPLIT_NAMES.items():
        item = base["synthetic"][runner.LINEAR_TRANSFER_TASK]["rows"][split]
        ref = archives["synthetic"]["synthetic"][runner.LINEAR_TRANSFER_TASK][label]["methods"]["Best_Known_Ref"]["per_graph_mean_total"]
        record(split, [("synthetic", split, i) for i in range(len(ref))], ref, item, history_synth["rows"][split]["edge_history"]["gap_pct"])
    for suite in SUITES:
        item = base["real"][suite]
        names = item["cases"]
        if suite == "tokyo":
            ref = [archives[suite]["main_table"]["Best_Known_Ref"]["total"]]
        else:
            groups = archives[suite]["networks" if suite == "sndlib" else "cases"]
            ref = [groups[name]["methods"]["Best_Known_Ref"]["total"] for name in names]
        record(suite, [(suite, name, 0) for name in names], ref, item, history_real["suites"][suite]["edge_history_gap_pct"])
    if expected != set(indices) or len(expected) != len(rows):
        raise ValueError("Incomplete or duplicated test coverage")
    return {"complete": True, **info, "archive_sha256": hashes, "summary": summary, "records": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--collect", nargs="+", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--weight-root", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.collect:
        if args.control is None:
            parser.error("--control is required for collection")
        report = collect(args.collect, args.control, args.weight_root)
    else:
        if args.reference is None or not 0 <= args.shard < args.shards:
            parser.error("A reference and valid shard are required")
        report = evaluate(args.weight_root, args.reference, args.shard, args.shards)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()

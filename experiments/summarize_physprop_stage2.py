"""Validate and summarize the two seed, synthetic-only PhysProp gate."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import fmean, median
import time

import numpy as np
import torch

import run_genfp as datasets
from diagnose_np_water_equal_tv import diagnose, summarize
from run_neural_physarum_v2 import BATCH_SIZE, SPLITS as LINEAR_SPLITS, _chart, _chunks, _load_data, _write_json
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file, sha256_tensors
from src.neural_physarum_v2 import NeuralPhysarumV2, rollout
from src.transport_feedback import HydraulicTransportFeedback
from summarize_np_water_causal import (
    SERVICE_TOL_M, SPLITS as WATER_SPLITS, VIEWS, contrast, delivery, late_counts, paired, read_arm,
    timing, two_way_ci, validate_evaluations,
)

SEEDS = (0, 1)
ARMS = ("gnn", "physprop")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def model_options(spec, water):
    options = dict(width=spec["width"], observation_encoding=spec["observation_encoding"],
                   backbone=spec.get("backbone", "gnn"), physprop_mode=spec.get("physprop_mode", "full"))
    if water:
        options.update(pressure=spec["pressure"], emergency_offset=spec["emergency_offset"],
                       hydraulic_fault_ratio=spec.get("hydraulic_fault_ratio"))
    else:
        options.update(max_action=spec["max_action"], pointwise_gru=spec["pointwise_gru"],
                       detach_physics_obs=spec["detach_physics_obs"])
    return options


def checked_pair(paths, records, hashes, seed, device, water):
    models, init = {}, {}
    for arm, path, record, digest in zip(ARMS, paths, records, hashes, strict=True):
        if sha256_file(path) != digest:
            raise ValueError(f"Weight fingerprint mismatch: {path}")
        spec = torch.load(path, map_location="cpu", weights_only=True)
        options = model_options(spec, water)
        if (spec["rung"], spec["seed"], options["backbone"], options["physprop_mode"]) != (3, seed, arm, "full"):
            raise ValueError(f"Wrong frozen checkpoint: {path}")
        if options["observation_encoding"] != "bounded" or (water and options["pressure"] != "tangent"):
            raise ValueError(f"Wrong physical channels: {path}")
        torch.manual_seed(seed * 100 + 3)
        initial = NeuralPhysarumV2(3, **options).double()
        if sha256_tensors(initial.state_dict()) != record["initial_sha256"]:
            raise ValueError(f"Initial state does not reproduce: {path}")
        init[arm] = sha256_tensors({k: v for k, v in initial.state_dict().items() if not k.startswith("layers.")})
        initial.load_state_dict(spec["state_dict"])
        models[arm] = initial.to(device).eval()
    if init["gnn"] != init["physprop"] or init["physprop"] != records[1]["shared_initial_sha256"]:
        raise ValueError(f"Paired common parameter initialization differs: {seed}")
    return models


@torch.no_grad()
def paired_latency(models, batches, chart_builder, device):
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    result = []
    for i, graph in enumerate(batches):
        chart = chart_builder(graph)
        row = {"graphs": graph.batch_size, "graph_batch_sha256": batch_fingerprint(graph)}
        for arm in (ARMS if i % 2 == 0 else ARMS[::-1]):
            if i == 0:
                rollout(models[arm], chart, graph)
            sync()
            start = time.perf_counter()
            path = rollout(models[arm], chart, graph)
            sync()
            row[arm] = time.perf_counter() - start
            row[f"{arm}_step_tv"] = [(.5 * (y - x).abs().sum(-1)).tolist()
                                     for x, y in zip(path.shares[:-1], path.shares[1:], strict=True)]
        result.append(row)
    n = sum(row["graphs"] for row in result)
    return {"batches": result, "graphs": n, "seconds_per_graph": {
        arm: sum(row[arm] for row in result) / n for arm in ARMS},
        "median_step_tv": {arm: [median(value for row in result for value in row[f"{arm}_step_tv"][step])
                                 for step in range(15)] for arm in ARMS}}


def group_linear(records, density):
    return {row["inputs_sha256"]: row for row in records if row["density"] == density}


def linear_results(root, historical, device):
    data, lanes, timing_rows = _load_data(device), {}, {}
    for seed in SEEDS:
        folders = (historical / "sparse" / f"seed{seed}", root / f"linear{seed}")
        records = tuple(read(path / "protocol.json") for path in folders)
        base, phys = records
        keys = ("task", "training_sha256", "selection_sha256", "references_sha256", "sparse_indices")
        if any(base[key] != phys[key] for key in keys) or len(base["sparse_indices"]) != 48:
            raise ValueError(f"Linear sparse protocol differs: seed {seed}")
        if base["references_sha256"] != sha256_file(historical / "sparse_refs.json"):
            raise ValueError("Frozen linear training-reference fingerprint differs")
        for r in records:
            lane = r["models"]["3"]
            hist = lane["history"]
            if (r["seed"] != seed or r["variant"]["stability_intervention"] != "sparse"
                    or [x["epoch"] for x in hist] != list(range(36))
                    or lane["best_epoch"] != min(hist, key=lambda x: x["selection_objective_t15"])["epoch"]):
                raise ValueError("Linear selection/budget mismatch")
            for split in LINEAR_SPLITS:
                if [x["inputs_sha256"] for x in r["evaluations"]["3"][split]] != [
                        x["inputs_sha256"] for x in data[split]]:
                    raise ValueError(f"Linear development split fingerprint mismatch: {split}")
        models = checked_pair([path / "rung3/best.pt" for path in folders], records,
                              [r["models"]["3"]["checkpoint_sha256"] for r in records], seed, device, False)
        lanes[seed] = records
        timing_rows[seed] = {}
        for split in LINEAR_SPLITS:
            for density in ("dense", "sparse"):
                timing_rows[seed][f"{split}_{density}"] = paired_latency(models, [
                    row["graph"] for row in data[split] if row["density"] == density], _chart, device)
        print(f"Linear seed {seed}: fingerprints checked and like-for-like forward timing complete", flush=True)
    table = {}
    for split in LINEAR_SPLITS:
        for density in ("dense", "sparse"):
            key = f"{split}_{density}"
            rows = [[group_linear(r["evaluations"]["3"][split], density) for r in lanes[seed]] for seed in SEEDS]
            if any(len(a) != 24 or a.keys() != b.keys() for a, b in rows):
                raise ValueError("Missing paired linear development graphs")
            effects = {}
            for step in (5, 15):
                deltas = np.array([[100 * (b[h]["checkpoints"][str(step)]["objective"]
                                           / a[h]["checkpoints"][str(step)]["objective"] - 1)
                                    for h in sorted(a)] for a, b in rows])
                effects[str(step)] = {**two_way_ci(deltas), "per_seed": deltas.mean(1).tolist(),
                                      "wins": int((deltas < 0).sum()), "cases": deltas.size}
            effects["median_tv15"] = {arm: median(
                row["checkpoints"]["15"]["final_share_tv"] for pair in rows for row in pair[j].values())
                for j, arm in enumerate(ARMS)}
            effects["timing"] = [timing_rows[s][key] for s in SEEDS]
            effects["mean_seconds_per_graph"] = {
                arm: fmean(timing_rows[s][key]["seconds_per_graph"][arm] for s in SEEDS) for arm in ARMS}
            table[key] = effects
    return {"development": table,
            "scales": {s: [x["propagation_scales"] for x in lanes[s][1]["models"]["3"]["history"]] for s in SEEDS}}


def water_results(root, historical, device):
    baseline = read(historical / "baseline/baselines.json")
    if baseline["fixed_scale"] != .75:
        raise ValueError("Wrong Fixed reference")
    adapter = HydraulicTransportFeedback()
    config = datasets._split_specs("water", False)
    data = {split: datasets.generate_synthetic_water_dataset(**config[split], dtype=torch.float64).to(device)
            for split in WATER_SPLITS}
    epochs_results = {}
    models = {}
    for epochs in (35, 105):
        cohorts = {a: [] for a in ARMS}
        for seed in SEEDS:
            old = read_arm(historical, "tangent", seed, epochs)
            new = read_arm(root, "water", seed, epochs)
            for key in ("adapter", "train_sha256", "selection_sha256", "refs_sha256", "selection_refs_sha256",
                        "anchors", "service_tolerance_m", "updates"):
                if old[key] != new[key]:
                    raise ValueError(f"Water protocol differs for {key}, seed {seed}")
            if (new["adapter"] != asdict(adapter) or new["selection_sha256"] != baseline["validation_sha256"]
                    or new["refs_sha256"] != sha256_file(historical / "train_refs.json")
                    or new["selection_refs_sha256"] != sha256_file(historical / "selection_refs.json")
                    or new["service_tolerance_m"] != SERVICE_TOL_M):
                raise ValueError("Water freeze fingerprint or service threshold differs")
            cohorts["gnn"].append(old)
            cohorts["physprop"].append(new)
            if epochs == 105:
                paths = [historical / f"tangent{seed}/best_e105.pt", root / f"water{seed}/best_e105.pt"]
                models[seed] = checked_pair(paths, (old, new), [old["checkpoint_sha256"], new["checkpoint_sha256"]],
                                            seed, device, True)
        by_split = {}
        for split, cases in WATER_SPLITS.items():
            rows = {arm: [run["evaluations"][split] for run in runs] for arm, runs in cohorts.items()}
            fixed = baseline["evaluations"]["fixed"][split]
            verify_keys = [batch_fingerprint(g) for g in _chunks(data[split], 1)]
            for run in rows["gnn"] + rows["physprop"]:
                validate_evaluations(run, cases, full_path=True)
                paired(run, fixed)
                if [row["inputs_sha256"] for row in run] != verify_keys:
                    raise ValueError("Live water evaluation fingerprint mismatch")
            by_split[split] = {
                "delivery": {arm: delivery([r for group in arm_rows for r in group], VIEWS, SERVICE_TOL_M)
                             for arm, arm_rows in rows.items()},
                "against_gnn": {v: contrast(rows["physprop"], rows["gnn"], v, SERVICE_TOL_M) for v in VIEWS},
                "against_fixed": {arm: {v: contrast(arm_rows, [fixed] * len(SEEDS), v, SERVICE_TOL_M)
                                         for v in ("15", "best_service")} for arm, arm_rows in rows.items()},
                "late_T11_15": {arm: late_counts(cohorts[arm], split, SERVICE_TOL_M, 10) for arm in ARMS},
                "archive_timing": {arm: timing(cohorts[arm], split, cases, "tangent") for arm in ARMS},
            }
            if epochs == 105:
                by_split[split]["equal_tv_reference"] = {}
                for arm in ARMS:
                    diag = []
                    for seed in SEEDS:
                        d, counters = diagnose(models[seed][arm], data[split], adapter)
                        diag.append({"seed": seed, "rows": d, "telemetry": counters})
                    by_split[split]["equal_tv_reference"][arm] = {"runs": diag, "summary": summarize(diag, verify_keys)}
                by_split[split]["paired_timing"] = [
                    paired_latency(models[s], _chunks(data[split], BATCH_SIZE), adapter.coordinates, device) for s in SEEDS]
                by_split[split]["mean_seconds_per_graph"] = {arm: fmean(
                    r["seconds_per_graph"][arm] for r in by_split[split]["paired_timing"]) for arm in ARMS}
                print(f"Water {split}: paired replay, equal-TV Fixed diagnostic and timing complete", flush=True)
        epochs_results[epochs] = {"splits": by_split,
            "best_epochs": {arm: [r["best_epoch"] for r in runs] for arm, runs in cohorts.items()},
            "checkpoint_sha256": {arm: [r["checkpoint_sha256"] for r in runs] for arm, runs in cohorts.items()},
            "scales": [[v["propagation_scales"] for v in r["run"]] for r in cohorts["physprop"]]}
    return epochs_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--linear", type=Path, required=True)
    parser.add_argument("--water", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--part", choices=("all", "linear", "water"), default="all")
    args = parser.parse_args()
    torch.set_num_threads(1)
    enable_strict_determinism(0)
    device = torch.device(args.device)
    result = {"seeds": list(SEEDS), "device": str(device),
              "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "source_sha256": sha256_file(Path(__file__))}
    if args.part in ("all", "linear"):
        result["linear"] = linear_results(args.root, args.linear, device)
    if args.part in ("all", "water"):
        result["water"] = water_results(args.root, args.water, device)
    _write_json(args.out, result)
    print(args.out, flush=True)


if __name__ == "__main__":
    main()

"""Verify E35 matched readouts and compare their use of the same fault signal."""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median
import time

import numpy as np
import torch

import run_genfp as datasets
from benchmark_np_water_anchors import water_score
from diagnose_np_water_equal_tv import align, gather_score
from diagnose_np_water_sensor_action import TRAIN_ROOT
from run_neural_physarum_v2 import BATCH_SIZE, _chunks, _write_json
from src.box_softmax import box_softmax
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file
from src.hanoi_hydraulics import track_gga_calls
from src.neural_physarum_v2 import NeuralPhysarumV2, rollout, uniform_native_shares
from src.physical_observables import hydraulic_batch, observe, prepare_topology
from src.transport_feedback import HydraulicTransportFeedback
from summarize_np_water_causal import (
    SERVICE_TOL_M, SPLITS, VIEWS, contrast, delivery, late_counts, paired, read_arm,
    timing, two_way_ci, validate_evaluations,
)

ARMS = ("concat", "action")
SEEDS = (0, 1)
REF_ROOT = Path("/mnt/data/Zhangxuheng/bioai_physprop_20261210_wgCuop/stage2")
FIELDS = ("total", "nom_diss_kw", "mean_n1_obj")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def restore(path, record, device):
    if sha256_file(path) != record["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch: {path}")
    spec = torch.load(path, weights_only=True, map_location="cpu")
    defaults = {"physprop_signal": "nominal", "fault_readout": "replace"}
    options = {k: spec.get(k, defaults.get(k)) for k in ("width", "pressure", "observation_encoding",
               "hydraulic_fault_ratio", "physprop_mode", "emergency_offset", "backbone",
               "physprop_signal", "fault_readout")}
    if (spec["seed"], spec["epoch"], spec["rung"], options["fault_readout"], options["physprop_signal"]) != (
            record["seed"], record["best_epoch"], 3, record.get("fault_readout", "replace"),
            record.get("physprop_signal", "nominal")):
        raise ValueError(f"Checkpoint configuration mismatch: {path}")
    model = NeuralPhysarumV2(3, **options).to(device=device, dtype=torch.float64).eval()
    model.load_state_dict(spec["state_dict"])
    return model


def paired_records(root, adapter, validation_digest):
    records = {a: [read_arm(root, a, s, 35) for s in SEEDS] for a in ARMS}
    shared = ("adapter", "anchors", "train_sha256", "selection_sha256", "refs_sha256",
              "selection_refs_sha256", "service_tolerance_m", "updates", "parameter_count")
    expected = records["concat"][0]
    for seed, concat, action in zip(SEEDS, records["concat"], records["action"], strict=True):
        a, b = concat["run"][0], action["run"][0]
        for stat in ("objective_t15", "mean_log_ratio_t15"):
            if not math.isclose(a[stat], b[stat], rel_tol=1e-9, abs_tol=1e-10):
                raise ValueError("Initial training readouts did not realize the same policy")
        if a["service_t15"] != b["service_t15"] or concat["base_initial_sha256"] != action["base_initial_sha256"]:
            raise ValueError("Paired initial parameter or service mismatch")
        for arm, run in zip(ARMS, (concat, action), strict=True):
            if (any(run[key] != expected[key] for key in shared) or run["fault_readout"] != arm
                    or run["physprop_signal"] != "fault_delta" or run["selection_sha256"] != validation_digest
                    or run["adapter"] != asdict(adapter) or run["seed"] != seed
                    or run["refs_sha256"] != sha256_file(TRAIN_ROOT / "train_refs.json")
                    or run["selection_refs_sha256"] != sha256_file(TRAIN_ROOT / "selection_refs.json")
                    or run["service_tolerance_m"] != SERVICE_TOL_M):
                raise ValueError(f"Frozen paired protocol mismatch: {arm} seed {seed}")
    return records


def closed_loop(records):
    out = {}
    for split, n in SPLITS.items():
        rows = {arm: [r["evaluations"][split] for r in records[arm]] for arm in ARMS}
        for arm in ARMS:
            for r in rows[arm]:
                validate_evaluations(r, n, full_path=True)
                paired(rows["concat"][0], r)
        out[split] = {
            "delivery": {arm: delivery([r for group in rows[arm] for r in group], VIEWS, SERVICE_TOL_M)
                         for arm in ARMS},
            "action_vs_concat": {v: contrast(rows["action"], rows["concat"], v, SERVICE_TOL_M) for v in VIEWS},
            "late_T11_15": {arm: late_counts(records[arm], split, SERVICE_TOL_M, 10) for arm in ARMS},
            "archive_timing": {arm: timing(records[arm], split, n, "tangent") for arm in ARMS},
        }
    return out


def next_shares(x, action, chart):
    return box_softmax(torch.where(chart.edge_mask, x, 1.).log() + action, chart)


def state_obs(x, chart, graph, top, adapter):
    return observe(x, chart, graph, top, perturb=True, encoding="bounded", pressure="tangent",
                   emergency_offset=adapter.n1_h_min_offset, propagation_medium=True, fault_alignment=True)


@torch.no_grad()
def intervention_and_timing(models, nominal, batch, adapter):
    arms = {arm: [] for arm in ARMS}
    tm = []
    device = batch.lengths.device
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else lambda: None
    for k, graph in enumerate(_chunks(batch, BATCH_SIZE)):
        top, chart = prepare_topology(graph), adapter.coordinates(graph)
        clean = hydraulic_batch(graph, top)
        x0 = x = uniform_native_shares(chart)
        memory = {arm: None for arm in ARMS}
        reference_memory = None
        with track_gga_calls() as prelude:
            for _ in range(2):
                fields = state_obs(x, chart, clean, top, adapter)
                for arm, model in models.items():
                    _, memory[arm] = model(fields, top, memory[arm], chart, x, x0)
                a, reference_memory = nominal(fields, top, reference_memory, chart, x, x0)
                x = next_shares(x, a, chart)
            fields = state_obs(x, chart, clean, top, adapter)
        if prelude.nominal_calls != 3 or prelude.n1_calls or prelude.other_calls:
            raise ValueError("Teacher-forced T2 probe used an unexpected physical solve")
        null = replace(fields, fault_covariance=torch.zeros_like(fields.fault_covariance))
        response_strength = fields.fault_covariance.diagonal(dim1=-2, dim2=-1).clamp_min(0.).sqrt()
        candidates = [x]
        arm_state = {}
        for arm, model in models.items():
            actual, h_on = model(fields, top, memory[arm], chart, x, x0)
            muted, h_off = model(null, top, memory[arm], chart, x, x0)
            if arm == "action":
                torch.testing.assert_close(h_on, h_off, atol=0, rtol=0)
            on, off = next_shares(x, actual, chart), next_shares(x, muted, chart)
            (eq_on, eq_off), tv_on, tv_off, eq_tv = align(x, on, off)
            candidates.extend((on, off, eq_on, eq_off))
            arm_state[arm] = eq_on, eq_off, tv_on, tv_off, eq_tv, h_on, h_off
        batch_idx = torch.arange(graph.batch_size, device=device).repeat(len(candidates))
        repeated = graph.slice(batch_idx)
        rep_chart = adapter.coordinates(repeated)
        designs = torch.cat(candidates)
        rep_chart.require_feasible(designs, atol=1e-12)
        exact = water_score(designs, rep_chart, repeated, adapter)
        for i in range(graph.batch_size):
            live = top.edge_mask[i]
            quiet = fields.nominal_rms[i, live] <= fields.nominal_rms[i, live].median()
            strong = response_strength[i, live] >= response_strength[i, live].median()
            tag = quiet & strong & (response_strength[i, live] > 1e-8)
            graph_hash = batch_fingerprint(graph.slice(slice(i, i+1)))
            before = gather_score(exact, i)
            for j, arm in enumerate(ARMS):
                eq_on, eq_off, tv_on, tv_off, eq_tv, h_on, h_off = arm_state[arm]
                row = {"inputs_sha256": graph_hash, "before": before, "tv_on": tv_on[i].item(),
                       "tv_off": tv_off[i].item(), "equal_tv": eq_tv[i].item(),
                       "equal_signal_effect_tv": (.5 * (eq_on[i] - eq_off[i]).abs().sum()).item(),
                       "hidden_change_norm": (h_on[i] - h_off[i]).norm().item(),
                       "quiet_responsive_edges": tag.count_nonzero().item(),
                       "equal_tagged_mass_on_minus_off": (eq_on[i, live] - eq_off[i, live])[tag].sum().item()}
                for v, label in enumerate(("on", "off", "equal_on", "equal_off")):
                    row[label] = gather_score(exact, (1 + 4 * j + v) * graph.batch_size + i)
                arms[arm].append(row)
        row = {"graphs": graph.batch_size, "batch_sha256": batch_fingerprint(graph), "repeats": []}
        for i in range(3):
            times = {}
            for arm in (ARMS if (i + k) % 2 == 0 else ARMS[::-1]):
                sync()
                t = time.perf_counter()
                with track_gga_calls() as calls:
                    rollout(models[arm], chart, graph)
                sync()
                if calls.nominal_calls != 15 or calls.n1_calls or calls.other_calls:
                    raise ValueError("Paired timing used an unexpected physical solve")
                times[arm] = {"seconds": time.perf_counter() - t, "gga": calls.to_dict()}
            if i:
                row["repeats"].append(times)
        tm.append(row)
    return arms, tm


def effect_by_seed(sets):
    result = {}
    for view, on, off in (("raw", "on", "off"), ("equal_tv", "equal_on", "equal_off")):
        rows = [v for seed in sets for v in seed]
        def feasible(r, arm):
            return r[arm]["nom_max_deficit"] <= SERVICE_TOL_M
        result[view] = {field: two_way_ci([
            [100 * (r[on][field] - r[off][field]) / max(r["before"][field], 1e-30) for r in run]
            for run in sets]) for field in FIELDS}
        result[view]["service_on_off"] = [sum(feasible(r, e) for r in rows) for e in (on, off)]
        result[view]["joint_service_total_pct"] = two_way_ci([
            [100 * (r[on]["total"] / r[off]["total"] - 1) if feasible(r, on) and feasible(r, off) else np.nan
             for r in run] for run in sets])
    result["median_equal_signal_effect_tv"] = median(r["equal_signal_effect_tv"] for r in rows)
    result["median_hidden_change_norm"] = median(r["hidden_change_norm"] for r in rows)
    result["mean_equal_tagged_mass_on_minus_off"] = fmean(r["equal_tagged_mass_on_minus_off"] for r in rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    enable_strict_determinism(0)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    adapter = HydraulicTransportFeedback()
    specs = datasets._split_specs("water", False)["validation"]
    data = datasets.generate_synthetic_water_dataset(**specs, dtype=torch.float64).to(device)
    graph_digest = batch_fingerprint(data)
    records = paired_records(args.root, adapter, graph_digest)
    official = closed_loop(records)
    probes = {a: [] for a in ARMS}
    timers = []
    for seed in SEEDS:
        nominal_record = read_arm(REF_ROOT, "water", seed, 35)
        nominal = restore(REF_ROOT / f"water{seed}/best_e35.pt", nominal_record, device)
        models = {a: restore(args.root / f"{a}{seed}/best_e35.pt", records[a][seed], device) for a in ARMS}
        arm_results, timing_rows = intervention_and_timing(models, nominal, data, adapter)
        for arm in ARMS:
            probes[arm].append(arm_results[arm])
        timers.append(timing_rows)
        print(f"seed={seed} matched-state and same-card timing complete", flush=True)
    timing_per_graph = {a: sum(median(r[a]["seconds"] for r in b["repeats"]) for seed in timers for b in seed)
                        / (len(SEEDS) * data.batch_size) for a in ARMS}
    checksum = sha256_file(Path(__file__))
    out = {"seeds": list(SEEDS), "device": str(device), "script_sha256": checksum,
           "validation_sha256": graph_digest, "closed_loop": official,
           "parameter_count": records["concat"][0]["parameter_count"],
           "best_epochs": {a: [r["best_epoch"] for r in records[a]] for a in ARMS},
           "checkpoint_sha256": {a: [r["checkpoint_sha256"] for r in records[a]] for a in ARMS},
           "reference_checkpoints_sha256": [sha256_file(REF_ROOT / f"water{s}/best_e35.pt") for s in SEEDS],
           "training_curves": {a: [r["run"] for r in records[a]] for a in ARMS},
           "intervention_rows": probes, "intervention": {a: effect_by_seed(probes[a]) for a in ARMS},
           "timing_rows": timers, "same_card_seconds_per_graph": timing_per_graph,
           "run_inputs_sha256": hashlib.sha256((args.root / "run_inputs.sha256").read_bytes()).hexdigest()}
    _write_json(args.out, out)
    print(args.out, flush=True)


if __name__ == "__main__":
    main()

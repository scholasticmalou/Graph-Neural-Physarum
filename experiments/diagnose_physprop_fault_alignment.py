"""Frozen T2 matched-state check of nominal versus fault-aligned signed propagation."""

import argparse
from dataclasses import asdict
import json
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
from src.determinism import batch_fingerprint, collect_provenance, enable_strict_determinism, sha256_file
from src.hanoi_hydraulics import track_gga_calls
from src.neural_physarum_v2 import NeuralPhysarumV2, uniform_native_shares
from src.physical_observables import hydraulic_batch, observe, prepare_topology
from src.transport_feedback import HydraulicTransportFeedback
from summarize_np_water_causal import two_way_ci

ARCHIVE = Path("/mnt/data/Zhangxuheng/bioai_physprop_20261210_wgCuop/stage2")
SIGNALS = ("nominal", "fault_delta")
SEEDS = (0, 1)
TOL = 1e-4
REPEATS = 3


def load_models(seed, digest, adapter, device):
    folder = ARCHIVE / f"water{seed}"
    record = json.loads((folder / "protocol_e105.json").read_text(encoding="utf-8"))
    checkpoint = folder / "best_e105.pt"
    if (record["checkpoint_sha256"] != sha256_file(checkpoint) or record["selection_sha256"] != digest
            or record["selection_refs_sha256"] != sha256_file(TRAIN_ROOT / "selection_refs.json")
            or record["adapter"] != asdict(adapter) or record["backbone"] != "physprop"):
        raise ValueError("PhysProp cohort does not match the frozen validation protocol")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if ((state["seed"], state["epoch"], state["pressure"], state["physprop_mode"],
         state["observation_encoding"], state.get("physprop_signal", "nominal"), state["hydraulic_fault_ratio"])
            != (seed, record["best_epoch"], "tangent", "full", "bounded", "nominal", None)):
        raise ValueError("Unexpected PhysProp checkpoint configuration")
    models = {}
    for signal in SIGNALS:
        model = NeuralPhysarumV2(3, width=state["width"], observation_encoding="bounded", pressure="tangent",
                                 backbone="physprop", emergency_offset=adapter.n1_h_min_offset,
                                 physprop_signal=signal).to(device=device, dtype=torch.float64).eval()
        model.load_state_dict(state["state_dict"])
        models[signal] = model
    return models, checkpoint


def advance(policy, chart, graph, topo, initial, x, hidden):
    obs = observe(x, chart, graph, topo, perturb=True, encoding="bounded", pressure="tangent",
                  emergency_offset=policy.emergency_offset, propagation_medium=True,
                  fault_alignment=policy.physprop_signal == "fault_delta")
    action, memory = policy(obs, topo, hidden, chart, x, initial)
    return box_softmax(torch.where(topo.edge_mask, x, 1.0).log() + action, chart), memory, obs


@torch.no_grad()
def run_seed(seed, batch, adapter, device):
    models, checkpoint = load_models(seed, batch_fingerprint(batch), adapter, device)
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else lambda: None
    rows, telemetry = [], []
    for graph in _chunks(batch, BATCH_SIZE):
        topo = prepare_topology(graph)
        chart, clean = adapter.coordinates(graph), hydraulic_batch(graph, topo)
        x0 = x = uniform_native_shares(chart)
        hidden = None
        with track_gga_calls() as history_calls:
            for _ in range(2):
                x, hidden, _ = advance(models["nominal"], chart, clean, topo, x0, x, hidden)
        if history_calls.total_calls != 2 or history_calls.n1_calls:
            raise ValueError("Unexpected T2 replay schedule")
        common = (chart, clean, topo, x0, x, hidden)
        outputs = {}
        record = {"graphs": graph.batch_size, "history_gga": history_calls.to_dict(), "repeats": []}
        for repeat in range(REPEATS + 1):
            measured = {}
            for arm in (SIGNALS if repeat % 2 == 0 else SIGNALS[::-1]):
                sync()
                start = time.perf_counter()
                with track_gga_calls() as calls:
                    outputs[arm] = advance(models[arm], *common)
                sync()
                if calls.total_calls != 1 or calls.nominal_calls != 1 or calls.n1_calls != 0:
                    raise ValueError("A signed propagation branch used an unexpected physical solve")
                measured[arm] = {"seconds": time.perf_counter() - start, "gga": calls.to_dict()}
            if repeat:
                record["repeats"].append(measured)
        y, _, _ = outputs["nominal"]
        z, _, obs = outputs["fault_delta"]
        (ny, fz), tv_y, tv_z, eq_tv = align(x, y, z)
        candidates = torch.cat((x, y, z, ny, fz))
        combined = graph.slice(torch.arange(graph.batch_size, device=device).repeat(5))
        cchart = adapter.coordinates(combined)
        cchart.require_feasible(candidates, atol=1e-12)
        with track_gga_calls() as scoring:
            scored = water_score(candidates, cchart, combined, adapter)
        record["offline_scoring_gga"] = scoring.to_dict()
        telemetry.append(record)
        strength = obs.fault_covariance.diagonal(dim1=-2, dim2=-1).clamp_min(0.).sqrt()
        for i in range(graph.batch_size):
            live = topo.edge_mask[i]
            quiet = obs.nominal_rms[i, live] <= obs.nominal_rms[i, live].median()
            responsive = (strength[i, live] >= strength[i, live].median()) & (strength[i, live] > 1e-8)
            tagged = quiet & responsive
            a, b = (v[i] - x[i] for v in (y, z))
            row = {"inputs_sha256": batch_fingerprint(graph.slice(slice(i, i + 1))),
                   "nominal_tv": tv_y[i].item(), "fault_tv": tv_z[i].item(), "equal_tv": eq_tv[i].item(),
                   "candidate_tv_difference": (0.5 * (z[i] - y[i]).abs().sum()).item(),
                   "displacement_cosine": ((a @ b) / (a.norm() * b.norm()).clamp_min(1e-30)).item(),
                   "quiet_responsive_edges": tagged.count_nonzero().item(),
                   "equal_tagged_mass_delta": ((fz[i, live] - ny[i, live])[tagged]).sum().item()}
            for j, label in enumerate(("before", "nominal", "fault_delta", "equal_nominal", "equal_fault_delta")):
                row[label] = gather_score(scored, j * graph.batch_size + i)
            rows.append(row)
    return {"seed": seed, "checkpoint_sha256": sha256_file(checkpoint), "rows": rows, "telemetry": telemetry}


def summarize(runs):
    matrix = [r["rows"] for r in runs]
    rows = [row for seed in matrix for row in seed]
    if [r["inputs_sha256"] for r in matrix[0]] != [r["inputs_sha256"] for r in matrix[1]]:
        raise ValueError("Seed alignment differs")
    out = {name: median(r[name] for r in rows) for name in (
        "nominal_tv", "fault_tv", "equal_tv", "candidate_tv_difference", "displacement_cosine",
        "quiet_responsive_edges", "equal_tagged_mass_delta")}
    out["graphs_times_seeds"] = len(rows)
    out["zero_equal_tv"] = sum(r["equal_tv"] <= 2e-12 for r in rows)
    out["state_service_qualified"] = sum(r["before"]["nom_max_deficit"] <= TOL for r in rows)
    out["mean_equal_tagged_mass_delta"] = fmean(r["equal_tagged_mass_delta"] for r in rows)
    out["tagged_mass_increase_decrease_tie"] = [
        sum(condition(r["equal_tagged_mass_delta"]) for r in rows)
        for condition in (lambda d: d > 1e-12, lambda d: d < -1e-12, lambda d: abs(d) <= 1e-12)]
    for view, x, y in (("raw", *SIGNALS), ("equal", "equal_nominal", "equal_fault_delta")):
        service = lambda r, k: r[k]["nom_max_deficit"] <= TOL
        report = {"service_nominal_fault": [sum(service(r, k) for r in rows) for k in (x, y)]}
        report["service_both_nominal_only_fault_only_neither"] = [
            sum((service(r, x), service(r, y)) == cell for r in rows)
            for cell in ((True, True), (True, False), (False, True), (False, False))]
        for field in ("total", "nom_diss_kw", "mean_n1_obj"):
            ratio = [[100 * (r[y][field] - r[x][field]) / max(r["before"][field], 1e-30)
                      for r in rr] for rr in matrix]
            report[field + "_pct_of_start"] = {**two_way_ci(ratio), "per_seed": [fmean(v) for v in ratio]}
        report["joint_service_total_pct"] = two_way_ci([
            [100 * (r[y]["total"] / r[x]["total"] - 1) if service(r, x) and service(r, y) else np.nan
             for r in rr] for rr in matrix])
        out[view] = report
    out["seconds_per_graph"] = {
        arm: sum(median(rep[arm]["seconds"] for rep in b["repeats"]) for r in runs for b in r["telemetry"]) / len(rows)
        for arm in SIGNALS}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    enable_strict_determinism(0)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    adapter = HydraulicTransportFeedback()
    specs = datasets._split_specs("water", False)["validation"]
    batch = datasets.generate_synthetic_water_dataset(**specs, dtype=torch.float64).to(device)
    refs = json.loads((TRAIN_ROOT / "selection_refs.json").read_text(encoding="utf-8"))
    if refs["selection_split_sha256"] != batch_fingerprint(batch):
        raise ValueError("The signed-propagation probe requires the frozen validation graphs")
    runs = [run_seed(seed, batch, adapter, device) for seed in SEEDS]
    summary = summarize(runs)
    result = {"scope": "frozen PhysProp checkpoint, same T2 material and GRU memory, canonical score",
              "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "split_sha256": batch_fingerprint(batch), "validation_spec": specs, "adapter": asdict(adapter),
              "source_and_weights": collect_provenance(source_files=[Path(__file__),
                  Path("src/neural_physarum_v2.py"), Path("src/physical_observables.py"),
                  Path("experiments/benchmark_np_water_anchors.py"),
                  Path("docs/method/GENFP_FAULT_RESPONSE_PROP_SPEC_2026-12-10.md")],
                  checkpoint_files=[ARCHIVE / f"water{s}/best_e105.pt" for s in SEEDS]),
              "runs": runs, "summary": summary}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    _write_json(args.out, result)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Measure whether exact nonlinear N-1 observations change frozen T10 actions."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import run_genfp as datasets
from benchmark_np_water_anchors import water_score
from run_neural_physarum_v2 import BATCH_SIZE, _chunks, _write_json
from src.box_softmax import box_softmax
from src.determinism import batch_fingerprint, collect_provenance, enable_strict_determinism
from src.hanoi_hydraulics import track_gga_calls
from src.neural_physarum_v2 import NeuralPhysarumV2, uniform_native_shares
from src.physical_observables import hydraulic_batch, observe, prepare_topology
from src.transport_feedback import HydraulicTransportFeedback


TRAIN_ROOT = Path("/mnt/data/Zhangxuheng/bioai_np_water_causal_20261210_GXPYb6")
SEEDS = range(5)
STEPS_BEFORE_PROBE = 10


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_policy(seed, adapter, device, selection_sha256):
    folder = TRAIN_ROOT / f"tangent{seed}"
    protocol = json.loads((folder / "protocol_e105.json").read_text(encoding="utf-8"))
    checkpoint_path = folder / "best_e105.pt"
    if protocol["checkpoint_sha256"] != sha256(checkpoint_path) or protocol["seed"] != seed:
        raise ValueError(f"Checkpoint provenance mismatch for tangent seed {seed}")
    history = protocol["run"]
    selected = min(history, key=lambda row: (-row["service_t15"], row["mean_log_ratio_t15"]))
    if (protocol["adapter"] != asdict(adapter) or protocol["selection_sha256"] != selection_sha256
            or protocol["best_epoch"] != selected["epoch"]):
        raise ValueError(f"Frozen water protocol mismatch for tangent seed {seed}")
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (saved["seed"], saved["epoch"], saved["rung"], saved["pressure"], saved["hydraulic_fault_ratio"]) != (
        seed, protocol["best_epoch"], 3, "tangent", None,
    ):
        raise ValueError(f"Unexpected frozen policy configuration for tangent seed {seed}")
    model = NeuralPhysarumV2(
        3, width=int(saved["width"]), observation_encoding="bounded", pressure="tangent",
        emergency_offset=adapter.n1_h_min_offset,
    ).to(device=device, dtype=torch.float64)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, {
        "seed": seed, "checkpoint_sha256": sha256(checkpoint_path),
        "selection_sha256": protocol["selection_sha256"], "best_epoch": protocol["best_epoch"],
    }


def exact_action_probe(model, chart, graph, topology, shares, hidden, initial, adapter):
    obs_tangent = observe(shares, chart, graph, topology, perturb=True, encoding="bounded",
                          pressure="tangent", emergency_offset=adapter.n1_h_min_offset)
    action_tangent, _ = model(obs_tangent, topology, hidden, chart, shares, initial)
    with track_gga_calls() as exact_calls:
        obs_exact = observe(
            shares, chart, graph, topology, perturb=True, encoding="bounded", pressure="tangent",
            emergency_offset=adapter.n1_h_min_offset, hydraulic_fault_ratio=adapter.d_fail_ratio,
        )
    action_exact, _ = model(obs_exact, topology, hidden, chart, shares, initial)
    logits_tangent = torch.where(topology.edge_mask, shares, 1.0).log() + action_tangent
    logits_exact = torch.where(topology.edge_mask, shares, 1.0).log() + action_exact
    next_tangent, next_exact = box_softmax(logits_tangent, chart), box_softmax(logits_exact, chart)
    chart.require_feasible(next_tangent, atol=1e-12)
    chart.require_feasible(next_exact, atol=1e-12)
    return obs_tangent, obs_exact, action_tangent, action_exact, next_tangent, next_exact, exact_calls


@torch.no_grad()
def run_seed(seed, batch, adapter, device):
    model, metadata = load_policy(seed, adapter, device, batch_fingerprint(batch))
    graph_rows = []
    rollout_calls_batches = []
    exact_calls_batches = []
    score_calls_batches = []
    seconds = dict(tangent_rollout=0.0, exact_probe=0.0, exact_scoring=0.0)

    for source in _chunks(batch, BATCH_SIZE):
        graph = hydraulic_batch(source, prepare_topology(source))
        topology = prepare_topology(graph)
        chart = adapter.coordinates(graph)
        initial = uniform_native_shares(chart)
        shares, hidden = initial, None
        if graph.lengths.is_cuda:
            torch.cuda.synchronize(graph.lengths.device)
        started = time.perf_counter()
        with track_gga_calls() as rollout_calls:
            for _ in range(STEPS_BEFORE_PROBE):
                obs = observe(shares, chart, graph, topology, perturb=True, encoding="bounded",
                              pressure="tangent", emergency_offset=adapter.n1_h_min_offset)
                action, hidden = model(obs, topology, hidden, chart, shares, initial)
                shares = box_softmax(torch.where(topology.edge_mask, shares, 1.0).log() + action, chart)
        if graph.lengths.is_cuda:
            torch.cuda.synchronize(graph.lengths.device)
        seconds["tangent_rollout"] += time.perf_counter() - started

        if graph.lengths.is_cuda:
            torch.cuda.synchronize(graph.lengths.device)
        started = time.perf_counter()
        (obs_tangent, obs_exact, action_tangent, action_exact, next_tangent,
         next_exact, exact_calls) = exact_action_probe(
            model, chart, graph, topology, shares, hidden, initial, adapter,
        )
        if graph.lengths.is_cuda:
            torch.cuda.synchronize(graph.lengths.device)
        seconds["exact_probe"] += time.perf_counter() - started

        if graph.lengths.is_cuda:
            torch.cuda.synchronize(graph.lengths.device)
        started = time.perf_counter()
        with track_gga_calls() as score_calls:
            before_score = water_score(chart.to_native(shares), chart, graph, adapter)
            tangent_score = water_score(chart.to_native(next_tangent), chart, graph, adapter)
            exact_score = water_score(chart.to_native(next_exact), chart, graph, adapter)
        if graph.lengths.is_cuda:
            torch.cuda.synchronize(graph.lengths.device)
        seconds["exact_scoring"] += time.perf_counter() - started

        rollout_calls_batches.append({"graphs": graph.batch_size, **rollout_calls.to_dict()})
        exact_calls_batches.append({"graphs": graph.batch_size, **exact_calls.to_dict()})
        score_calls_batches.append({"graphs": graph.batch_size, **score_calls.to_dict()})
        if (rollout_calls.total_calls != 10 or rollout_calls.n1_calls != 0
                or exact_calls.n1_calls != 1 or exact_calls.nominal_calls != 1
                or score_calls.n1_calls != 3 or score_calls.nominal_calls != 3):
            raise ValueError("Unexpected GGA schedule in paired T10 action probe")

        em, nm = topology.edge_mask, topology.node_mask
        valid_action_pairs = em & (action_tangent.abs() > 1e-8) & (action_exact.abs() > 1e-8)
        action_gap = (action_exact - action_tangent).abs()
        denominator = action_tangent.norm(dim=-1) * action_exact.norm(dim=-1)
        cosine = (action_tangent * action_exact).sum(-1) / denominator.clamp_min(1e-30)
        for i in range(graph.batch_size):
            current = before_score["total"][i].item()
            tangent_cost, exact_cost = tangent_score["total"][i].item(), exact_score["total"][i].item()
            row = {
                "inputs_sha256": batch_fingerprint(source.slice(slice(i, i + 1))),
                "current_service": bool(before_score["nom_max_deficit"][i] <= 1e-4),
                "tangent_action_service": bool(tangent_score["nom_max_deficit"][i] <= 1e-4),
                "exact_action_service": bool(exact_score["nom_max_deficit"][i] <= 1e-4),
                "tangent_action_cost_delta_pct": 100 * (tangent_cost / current - 1),
                "exact_action_cost_delta_pct": 100 * (exact_cost / current - 1),
                "exact_vs_tangent_action_cost_change_pct": 100 * (exact_cost / tangent_cost - 1),
                "edge_observation_mae": obs_exact.edge[i, em[i]].sub(
                    obs_tangent.edge[i, em[i]],
                ).abs().mean(0).tolist(),
                "node_observation_mae": obs_exact.node[i, nm[i]].sub(
                    obs_tangent.node[i, nm[i]],
                ).abs().mean(0).tolist(),
                "action_mean_abs_gap": action_gap[i, em[i]].mean().item(),
                "action_sign_flip_fraction": (
                    (action_tangent[i, valid_action_pairs[i]].sign()
                     != action_exact[i, valid_action_pairs[i]].sign()).double().mean().item()
                    if valid_action_pairs[i].any() else 0.0
                ),
                "action_sign_flip_eligible_edges": int(valid_action_pairs[i].sum().item()),
                "action_cosine": cosine[i].item(),
                "tangent_action_saturation_fraction": (
                    action_tangent[i, em[i]].abs() >= 0.95 * model.max_action
                ).double().mean().item(),
                "exact_action_saturation_fraction": (
                    action_exact[i, em[i]].abs() >= 0.95 * model.max_action
                ).double().mean().item(),
                "next_share_total_variation": 0.5 * (next_exact[i] - next_tangent[i]).abs().sum().item(),
                "tangent_action_cost": tangent_cost, "exact_action_cost": exact_cost,
                "current_cost": current,
            }
            if not all(np.isfinite(value) for value in row.values()
                       if isinstance(value, (int, float)) and not isinstance(value, bool)):
                raise FloatingPointError("Nonfinite T10 sensor-action diagnostic")
            graph_rows.append(row)

    return {**metadata, "seconds": seconds, "rollout_gga_batches": rollout_calls_batches,
            "exact_probe_gga_batches": exact_calls_batches, "score_gga_batches": score_calls_batches,
            "rows": graph_rows}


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
    selection_refs = json.loads((TRAIN_ROOT / "selection_refs.json").read_text(encoding="utf-8"))
    if selection_refs["selection_split_sha256"] != batch_fingerprint(batch):
        raise ValueError("T10 action diagnostic validation fingerprint differs from training")
    runs = [run_seed(seed, batch, adapter, device) for seed in SEEDS]
    rows = [row for run in runs for row in run["rows"]]
    if len(rows) != batch.batch_size * len(SEEDS) or len({r["inputs_sha256"] for r in rows}) != batch.batch_size:
        raise ValueError("T10 action diagnostic did not cover each validation graph and seed once")
    sources = [
        Path(__file__), Path("experiments/train_np_water_anchors.py"),
        Path("experiments/benchmark_np_water_anchors.py"), Path("experiments/run_genfp.py"),
        Path("src/physical_observables.py"), Path("src/neural_physarum_v2.py"),
        Path("src/transport_feedback.py"), Path("src/material_coordinates.py"),
        Path("src/box_softmax.py"), Path("src/determinism.py"),
    ]
    out = {
        "diagnostic": "frozen tangent checkpoints; paired T10 state and GRU memory; exact N-1 sensor substitution",
        "device": str(device), "validation_spec": specs,
        "validation_sha256": batch_fingerprint(batch),
        "service_tolerance_m": 1e-4, "steps_before_probe": STEPS_BEFORE_PROBE,
        "fault_ratio": adapter.d_fail_ratio, "adapter": asdict(adapter),
        "provenance": collect_provenance(
            source_files=sources,
            checkpoint_files=[TRAIN_ROOT / f"tangent{seed}" / "best_e105.pt" for seed in SEEDS],
        ),
        "runs": runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    _write_json(args.out, out)
    print(args.out)


if __name__ == "__main__":
    main()

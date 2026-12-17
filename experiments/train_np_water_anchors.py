"""Fit the bounded GNN-GRU policy with exact nonlinear hydraulic supervision."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
from statistics import fmean
import time

import numpy as np
import torch

from benchmark_np_water_anchors import ANCHORS, anchor_loss, water_score
import run_genfp as datasets
from run_neural_physarum_v2 import (
    BATCH_SIZE, EPOCHS, GRAD_CLIP, LEARNING_RATE, SEEDS, WEIGHT_DECAY, WIDTH, _chunks, _write_json,
)
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file, sha256_tensors
from src.genfp_rollout import run_genfp
from src.genfp_factorized import ConstantGlobalScalePolicy, bind_response
from src.hanoi_hydraulics import track_gga_calls
from src.neural_physarum_v2 import BACKBONES, FAULT_READOUTS, PHYSPROP_MODES, PHYSPROP_SIGNALS, NeuralPhysarumV2, rollout
from src.transport_feedback import HydraulicTransportFeedback


SERVICE_TOL_M = 1e-4
SCORE_KEYS = ("total", "nom_max_deficit", "nom_diss_kw", "nom_min_pressure", "mean_n1_obj")


def selection_metrics(rows, unit_rows):
    if [r["inputs_sha256"] for r in rows] != [r["inputs_sha256"] for r in unit_rows]:
        raise ValueError("Unit and validation graph fingerprints differ")
    terminal = [r["anchors"]["15"] for r in rows]
    scores = [r["total"] for r in terminal]
    refs = [r["anchors"]["15"]["total"] for r in unit_rows]
    if not all(math.isfinite(v) and v > 0 for v in scores + refs):
        raise ValueError("Selection requires positive finite objectives")
    return (sum(r["nom_max_deficit"] <= SERVICE_TOL_M for r in terminal),
            fmean(math.log(v) - math.log(ref) for v, ref in zip(scores, refs)))


@torch.no_grad()
def evaluate_fixed(adapter, batch, scale, *, full):
    rows = []
    for graph in _chunks(batch, 1):
        policy = None if scale == 1.0 else bind_response(ConstantGlobalScalePolicy(scale).to(graph.lengths), graph)
        initial = datasets._initial(adapter, graph)
        result = run_genfp(adapter, graph, initial, steps=15, response_policy=policy,
                           service_tol_m=SERVICE_TOL_M)
        def score(design):
            return {"total": design.feedback.objective.item(),
                    "nom_max_deficit": design.feedback.scores["nom_max_deficit"].item()}
        rows.append({"inputs_sha256": batch_fingerprint(graph), "anchors": {"15": score(result.last)},
                     "best_service": score(result.best_service) if full and result.best_service else None})
    return rows


@torch.no_grad()
def freeze_references(adapter, train, path):
    rows = []
    for batch in _chunks(train, 1):
        x0 = datasets._initial(adapter, batch)
        result = run_genfp(adapter, batch, x0, steps=15)
        value = result.last.feedback.objective.item()
        if not math.isfinite(value) or value <= 0:
            raise FloatingPointError("Invalid hydraulic Unit reference")
        rows.append({"inputs_sha256": batch_fingerprint(batch), "value": value,
                     "accepted": sum(row.status == "accepted" for row in result.trace),
                     "deficit": result.last.feedback.scores["nom_max_deficit"].item()})
    _write_json(path, {"adapter": asdict(adapter), "rows": rows})


@torch.no_grad()
def evaluate(model, adapter, batch, *, full, telemetry=None):
    rows = []
    for graph in _chunks(batch, BATCH_SIZE):
        chart = adapter.coordinates(graph)
        def clock():
            if graph.lengths.is_cuda:
                torch.cuda.synchronize(graph.lengths.device)
            return time.perf_counter()

        started = clock() if telemetry is not None else None
        with track_gga_calls() as adapt_calls:
            trajectory = rollout(model, chart, graph, steps=15)
        adapted = clock() if telemetry is not None else None
        scores = {}
        with track_gga_calls() as score_calls:
            for step in (range(16) if full else (15,)):
                metrics = water_score(trajectory.shares[step], chart, graph, adapter)
                for name in SCORE_KEYS:
                    if not torch.isfinite(metrics[name]).all():
                        raise FloatingPointError(f"Nonfinite hydraulic scoring metric {name}")
                scores[step] = {key: metrics[key].tolist() for key in SCORE_KEYS}
        if telemetry is not None:
            telemetry.append({"graphs": graph.batch_size, "adapt_seconds": adapted - started,
                              "audit_seconds": clock() - adapted, "adapt_gga": adapt_calls.to_dict(),
                              "audit_gga": score_calls.to_dict()})
        for i in range(graph.batch_size):
            path = {step: {k: v[i] for k, v in values.items()} for step, values in scores.items()}
            eligible = [step for step, row in path.items() if row["nom_max_deficit"] <= SERVICE_TOL_M]
            best_step = min(eligible, key=lambda step: path[step]["total"]) if eligible else None
            rows.append({"inputs_sha256": batch_fingerprint(graph.slice(slice(i, i + 1))),
                         "anchors": {str(step): path[step] for step in ANCHORS if step in path},
                         "best_service_step": best_step,
                         "best_service": path[best_step] if best_step is not None else None,
                         **({"path": list(path.values())} if full and telemetry is not None else {})})
    return rows


def train_model(adapter, make_batch, refs_path, output, seed, device, *, pressure="legacy", epochs=EPOCHS,
                selection_refs=None, exact_faults=False, backbone="gnn", physprop_mode="full",
                physprop_signal="nominal", fault_readout="replace"):
    if backbone == "physprop" and (pressure != "tangent" or exact_faults or selection_refs is None):
        raise ValueError("Water PhysProp requires tangent observations and frozen feas_norm selection")
    train, selection = (make_batch(name) for name in ("train", "validation"))
    refs = json.loads(refs_path.read_text(encoding="utf-8"))
    if refs["adapter"] != asdict(adapter) or [row["inputs_sha256"] for row in refs["rows"]] != [
            batch_fingerprint(batch) for batch in _chunks(train, 1)]:
        raise ValueError("Hydraulic training references differ from the live protocol")
    values = torch.tensor([row["value"] for row in refs["rows"]], dtype=torch.float64, device=device)
    if not ((values > 0) & torch.isfinite(values)).all():
        raise ValueError("Invalid hydraulic Unit reference vector")
    torch.manual_seed(seed * 100 + 3)
    model_options = dict(width=WIDTH, observation_encoding="bounded", pressure=pressure,
                         backbone=backbone, physprop_mode=physprop_mode,
                         physprop_signal=physprop_signal, fault_readout=fault_readout,
                         emergency_offset=adapter.n1_h_min_offset,
                         hydraulic_fault_ratio=adapter.d_fail_ratio if exact_faults else None)
    model = NeuralPhysarumV2(3, **model_options).to(device=device, dtype=torch.float64)
    unit_rows = None
    if selection_refs is not None:
        selection_payload = json.loads(selection_refs.read_text(encoding="utf-8"))
        if selection_payload["selection_split_sha256"] != batch_fingerprint(selection):
            raise ValueError("Selection reference split differs from live inputs")
        unit_rows = selection_payload["unit_rows"]
    initial_sha = sha256_tensors(model.state_dict())
    shared_initial_sha = sha256_tensors({k: v for k, v in model.state_dict().items() if not k.startswith("layers.")})
    base_initial_sha = sha256_tensors(model.base_policy_state_dict())
    parameter_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    order_rng = np.random.default_rng(seed)
    best = None
    history = []
    for epoch in range(epochs + 1):
        started = time.perf_counter()
        losses = []
        if epoch:
            model.train()
            order = order_rng.permutation(train.batch_size)
            for start in range(0, len(order), BATCH_SIZE):
                index = torch.as_tensor(order[start:start + BATCH_SIZE], device=device)
                batch = train.slice(index)
                chart = adapter.coordinates(batch)
                optimizer.zero_grad(set_to_none=True)
                trajectory = rollout(model, chart, batch)
                scores = torch.stack([water_score(trajectory.shares[step], chart, batch, adapter)["total"]
                                      for step in ANCHORS])
                loss = anchor_loss(scores / values[index])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite anchor loss at epoch {epoch}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP, error_if_nonfinite=True)
                optimizer.step()
                losses.append(loss.item())
        model.eval()
        validation = evaluate(model, adapter, selection, full=False)
        val = fmean(row["anchors"]["15"]["total"] for row in validation)
        service = sum(row["best_service"] is not None for row in validation)
        log_ratio = None
        rank = (val,)
        if unit_rows is not None:
            service, log_ratio = selection_metrics(validation, unit_rows)
            rank = (-service, log_ratio)
        if best is None or rank < best:
            best = rank
            torch.save({"seed": seed, "epoch": epoch, "rung": 3, **model_options,
                        "state_dict": model.state_dict()}, output / "best.pt")
        history.append({"epoch": epoch, "objective_t15": val,
                        "service_t15": service, "mean_log_ratio_t15": log_ratio,
                        "propagation_scales": model.propagation_scales(),
                        "train_loss": fmean(losses) if losses else None, "seconds": time.perf_counter() - started})
        _write_json(output / "history.json", history)
        print(f"seed={seed} epoch={epoch} objective={val:.10g} service={history[-1]['service_t15']}", flush=True)
        if epoch in (EPOCHS, epochs):
            saved = torch.load(output / "best.pt", weights_only=True, map_location="cpu")
            frozen = output / f"best_e{epoch}.pt"
            torch.save(saved, frozen)
            selected = NeuralPhysarumV2(3, **model_options).to(device=device, dtype=torch.float64)
            selected.load_state_dict(saved["state_dict"])
            selected.eval()
            telemetry = {split: [] for split in ("id", "ood42")}
            results = {split: evaluate(selected, adapter, make_batch(split), full=True,
                                       telemetry=telemetry[split] if unit_rows is not None else None)
                       for split in telemetry}
            payload = {"seed": seed, "adapter": asdict(adapter), "anchors": list(ANCHORS),
                                           "run": history, "best_epoch": saved["epoch"],
                       "backbone": backbone, "physprop_mode": physprop_mode, "shared_initial_sha256": shared_initial_sha,
                       "physprop_signal": physprop_signal, "fault_readout": fault_readout,
                       "base_initial_sha256": base_initial_sha, "parameter_count": parameter_count,
                                           "checkpoint_sha256": sha256_file(frozen), "pressure": pressure,
                                           "hydraulic_fault_ratio": model_options["hydraulic_fault_ratio"],
                                           "selection_refs_sha256": (sha256_file(selection_refs)
                                                                     if selection_refs else None),
                                           "telemetry": telemetry,
                                           "initial_sha256": initial_sha, "updates": epoch * (train.batch_size // BATCH_SIZE),
                                           "refs_sha256": sha256_file(refs_path),
                                           "train_sha256": batch_fingerprint(train),
                                           "selection_sha256": batch_fingerprint(selection),
                                           "service_tolerance_m": SERVICE_TOL_M, "evaluations": results}
            _write_json(output / f"protocol_e{epoch}.json", payload)
            if epoch == epochs:
                _write_json(output / "protocol.json", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=0, choices=SEEDS)
    parser.add_argument("--freeze-references", action="store_true")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--epochs", type=int, default=EPOCHS, choices=(35, 105))
    parser.add_argument("--pressure", choices=("legacy", "zero", "tangent"), default="legacy")
    parser.add_argument("--exact-faults", action="store_true")
    parser.add_argument("--backbone", choices=BACKBONES, default="gnn")
    parser.add_argument("--physprop-mode", choices=PHYSPROP_MODES, default="full")
    parser.add_argument("--physprop-signal", choices=PHYSPROP_SIGNALS, default="nominal")
    parser.add_argument("--fault-readout", choices=FAULT_READOUTS, default="replace")
    parser.add_argument("--selection-refs", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if not args.freeze_references and args.out is None:
        parser.error("--out is required for training")
    if args.exact_faults and (args.pressure != "tangent" or args.selection_refs is None):
        parser.error("--exact-faults requires --pressure tangent and --selection-refs")
    if args.backbone == "physprop" and (args.pressure != "tangent" or args.exact_faults or args.selection_refs is None):
        parser.error("--backbone physprop requires tangent observations and --selection-refs, without --exact-faults")
    if args.backbone == "gnn" and args.physprop_mode != "full":
        parser.error("PhysProp modes require --backbone physprop")
    if args.fault_readout != "replace" and (args.backbone != "physprop" or args.physprop_signal != "fault_delta"
                                           or args.physprop_mode != "full" or args.baseline or args.freeze_references):
        parser.error("--fault-readout concat/action requires a full PhysProp fault_delta training arm")
    enable_strict_determinism(args.seed)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    adapter = HydraulicTransportFeedback()
    specs = datasets._split_specs("water", False)

    def make_batch(name):
        return datasets.generate_synthetic_water_dataset(**specs[name], dtype=torch.float64).to(device)

    if args.freeze_references:
        freeze_references(adapter, make_batch("train"), args.references)
    elif args.baseline:
        grid = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)
        selection = make_batch("validation")
        scores = {scale: fmean(r["anchors"]["15"]["total"] for r in evaluate_fixed(
            adapter, selection, scale, full=False)) for scale in grid}
        fixed = min(scores, key=scores.get)
        args.out.mkdir(parents=True, exist_ok=True)
        _write_json(args.out / "baselines.json", {"validation_sha256": batch_fingerprint(selection),
                    "fixed_scale": fixed, "validation_scores": scores,
                    "evaluations": {label: {split: evaluate_fixed(adapter, make_batch(split), scale, full=True)
                                            for split in ("id", "ood42")}
                                    for label, scale in (("unit", 1.0), ("fixed", fixed))}})
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        train_model(adapter, make_batch, args.references, args.out, args.seed, device,
                    pressure=args.pressure, epochs=args.epochs, selection_refs=args.selection_refs,
                    exact_faults=args.exact_faults, backbone=args.backbone, physprop_mode=args.physprop_mode,
                    physprop_signal=args.physprop_signal, fault_readout=args.fault_readout)


if __name__ == "__main__":
    main()

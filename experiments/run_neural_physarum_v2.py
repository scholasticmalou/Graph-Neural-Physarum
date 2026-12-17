"""Train and evaluate the four-rung linear Neural Physarum MVP."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file
from src.material_coordinates import MaterialCoordinates
from src.neural_physarum_v2 import BACKBONES, PHYSPROP_MODES, ClassicalPhysarum, NeuralPhysarumV2, rollout
from src.physical_observables import OBSERVATION_ENCODINGS, prepare_topology
from src.physics import compute_n_minus_1_dissipation, solve_kirchhoff


TASK = {"regime": "multicommodity_fullcover", "gamma": 0.5, "lambda_fail": 0.5,
        "fault": "absolute_floor", "fault_ratio": 1e-3, "fault_weighting": "uniform"}
SEEDS = (0, 1, 2, 3, 4)
CHECKPOINTS = (5, 10, 15)
SPLITS = ("regression_48", "fresh_iid_48")
BATCH_SIZE = 8
WIDTH = 32
RHO = 0.8
EPOCHS = 35
LEARNING_RATE = 2.5e-3
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
ALPHAS = (0.5, 1.0, 1.5, 2.0)
MUS = (0.05, 0.2, 0.5, 1.0, 2.0)


def _write_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _chunks(batch, size):
    for start in range(0, batch.batch_size, size):
        yield batch.slice(slice(start, start + size))


def _chart(graph, task=TASK):
    return MaterialCoordinates(graph.lengths, graph.budget, graph.edge_mask, task["gamma"], 1e-4)


def _score_components(shares, graph, chart=None, *, task=TASK):
    native = (_chart(graph, task) if chart is None else chart).to_native(shares)
    weight = task["lambda_fail"]
    state = solve_kirchhoff(native, graph.lengths, graph.edge_index, graph.demands,
                            graph.node_mask, graph.edge_mask, compute_resistance=weight > 0)
    if weight == 0:
        return state["total_dissipation64"], None, 0
    fault = compute_n_minus_1_dissipation(
        native, graph.lengths, state, graph.budget, task["gamma"], d_fail_ratio=task["fault_ratio"],
        edge_mask=graph.edge_mask, mode=task["fault"], weighting=task["fault_weighting"],
        edge_index=graph.edge_index, demands=graph.demands, node_mask=graph.node_mask,
    )
    return state["total_dissipation64"], fault["mean_n1"], fault["fallback_count"]


def _score(shares, graph, chart=None, *, task=TASK):
    nominal, fault, fallbacks = _score_components(shares, graph, chart, task=task)
    weight = task["lambda_fail"]
    objective = nominal if fault is None else (1 - weight) * nominal + weight * fault
    return objective, fallbacks


@torch.no_grad()
def _freeze_references(train, destination, *, task=TASK):
    from experiments.run_genfp import _initial
    from src.genfp_rollout import run_genfp
    from src.transport_feedback import LinearTransportFeedback

    adapter = LinearTransportFeedback(gamma=task["gamma"], lambda_fail=task["lambda_fail"],
                                      d_fail_ratio=task["fault_ratio"], failure_mode=task["fault"],
                                      weighting=task["fault_weighting"])
    rows = []
    for graph in _chunks(train, 1):
        result = run_genfp(adapter, graph, _initial(adapter, graph), steps=15)
        rows.append({"inputs_sha256": batch_fingerprint(graph), "objective": result.last.feedback.objective.item()})
    destination.parent.mkdir(parents=True, exist_ok=True)
    _write_json(destination, {"reference": "GenFP Unit T15", "task": task, "rows": rows})


def _read_references(train, path, *, task=TASK):
    payload = json.loads(path.read_text())
    rows = payload["rows"]
    actual = [batch_fingerprint(graph) for graph in _chunks(train, 1)]
    if (payload["task"] != task or payload["reference"] != "GenFP Unit T15"
            or [row["inputs_sha256"] for row in rows] != actual):
        raise ValueError("Unit references must match the frozen training inputs and task")
    values = torch.tensor([row["objective"] for row in rows], dtype=torch.float64, device=train.lengths.device)
    if not (torch.isfinite(values) & (values > 0)).all():
        raise ValueError("Unit references must be positive and finite")
    return values


def _load_data(device):
    from experiments.run_genfp_factorized import _load_suite_a_train_val, _load_transfer_val_items
    from experiments.validate_candidate_ab import _load_fresh_linear_items

    train, val = _load_suite_a_train_val(device)
    return {"train": train, "selection": val, "regression_48": _load_transfer_val_items(device),
            "fresh_iid_48": _load_fresh_linear_items(device)}


def _loss_for_states(states, graph, reference, chart=None, *, task=TASK):
    horizon = len(states) - 1
    weights = states[-1].new_tensor([RHO ** (horizon - step) for step in range(1, horizon + 1)])
    weights /= weights.sum()
    chart = _chart(graph, task) if chart is None else chart
    losses = torch.stack([(_score(shares, graph, chart, task=task)[0] / reference).log()
                          for shares in states[1:]])
    return (weights[:, None] * losses).sum(0).mean()


@torch.no_grad()
def _evaluate_policy(policy, graph, checkpoints=CHECKPOINTS, *, task=TASK):
    def synchronize():
        if graph.lengths.is_cuda:
            torch.cuda.synchronize(graph.lengths.device)

    result = {}
    for step in checkpoints:
        synchronize()
        start = time.perf_counter()
        chart = _chart(graph, task)
        trajectory = rollout(policy, chart, graph, steps=step)
        synchronize()
        adapted = time.perf_counter()
        value, fallbacks = _score(trajectory.shares[-1], graph, chart, task=task)
        synchronize()
        end = time.perf_counter()
        mask = graph.edge_mask
        action = trajectory.actions[-1][mask]
        final = trajectory.shares[-1]
        result[str(step)] = {
            "objective": value.item(), "adaptation_seconds": adapted - start,
            "scoring_seconds": end - adapted, "elapsed_seconds": end - start,
            "adaptation_state_solves": step, "scoring_nominal_solves": 1,
            "scoring_direct_fault_solves": fallbacks, "scenarios_per_state": graph.demands.shape[-1],
            "scoring_rank_one_faults": int(graph.edge_mask.sum()) - fallbacks if task["lambda_fail"] > 0 else 0,
            "final_centered_action_max": (action - action.mean()).abs().max().item(),
            "final_share_tv": (0.5 * (final - trajectory.shares[-2]).abs().sum()).item(),
            "final_lower_bound_hits": int((final[mask] <= chart.lower[mask] + 1e-8).sum()),
        }
    return {"checkpoints": result, "inputs_sha256": batch_fingerprint(graph)}


def _prepare_selection(selection, task=TASK):
    return [(g, _chart(g, task), prepare_topology(g)) for g in _chunks(selection, BATCH_SIZE)]


@torch.no_grad()
def _selection_scores(policy, batches, task=TASK):
    scores = []
    for graph, chart, topology in batches:
        trace = rollout(policy, chart, graph, steps=15, topology=topology)
        scores.extend(_score(trace.shares[-1], graph, chart, task=task)[0].tolist())
    return scores


def _select_classical(selection):
    batches = _prepare_selection(selection)
    selected = {}
    for perturb in (False, True):
        grid = []
        for alpha in ALPHAS:
            for mu in MUS:
                scores = _selection_scores(ClassicalPhysarum(alpha, mu, perturb=perturb), batches)
                grid.append({"alpha": alpha, "mu": mu, "mean_validation_objective": fmean(scores), "scores": scores})
        best = min(grid, key=lambda row: row["mean_validation_objective"])
        selected["perturb" if perturb else "state"] = {**best, "grid": grid}
    return selected


def _train_one(model, data, refs, seed, output_dir, *, task=TASK, make_perturbation=None):
    train = data["train"]
    selection = _prepare_selection(data["selection"], task)
    optim = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    best, best_epoch = math.inf, None
    history = []
    started = time.perf_counter()
    order_rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "best.pt"
    for epoch in range(EPOCHS + 1):
        losses = []
        if epoch:
            model.train()
            order = order_rng.permutation(train.batch_size)
            for start in range(0, len(order), BATCH_SIZE):
                index = torch.as_tensor(order[start:start + BATCH_SIZE], device=refs.device)
                graph = train.slice(index)
                chart = _chart(graph, task)
                optim.zero_grad(set_to_none=True)
                perturb = None if make_perturbation is None else make_perturbation(chart)
                trace = rollout(model, chart, graph, steps=15, perturb_at_step=perturb)
                loss = _loss_for_states(trace.shares, graph, refs[index], chart, task=task)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite Rung {model.rung} loss at epoch {epoch}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP, error_if_nonfinite=True)
                optim.step()
                losses.append(loss.item())
        model.eval()
        val = fmean(_selection_scores(model, selection, task))
        if not math.isfinite(val):
            raise FloatingPointError(f"Nonfinite Rung {model.rung} selection score at epoch {epoch}")
        history.append({"epoch": epoch, "selection_objective_t15": val,
                        "train_loss": fmean(losses) if losses else None,
                        "propagation_scales": model.propagation_scales(),
                        "training_seconds": time.perf_counter() - started})
        if val < best:
            best, best_epoch = val, epoch
            torch.save({"rung": model.rung, "seed": seed, "state_dict": model.state_dict(), "width": WIDTH,
                        "max_action": model.max_action, "detach_physics_obs": model.detach_physics_obs,
                        "observation_encoding": model.observation_encoding, "pointwise_gru": model.pointwise_gru,
                        "backbone": model.backbone, "physprop_mode": model.physprop_mode,
                        "best_epoch": best_epoch, "selection_objective_t15": best}, checkpoint)
        _write_json(output_dir / "history.json", history)
        print(f"rung={model.rung} seed={seed} epoch={epoch} selection={val:.10g}", flush=True)
    saved = torch.load(checkpoint, weights_only=True, map_location=refs.device)
    model.load_state_dict(saved["state_dict"])
    return {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
            "selection_objective_t15": best, "best_epoch": best_epoch, "history": history}


@torch.no_grad()
def _evaluate_split(policy, items):
    rows = []
    _evaluate_policy(policy, items[0]["graph"], checkpoints=(15,))
    for item in items:
        row = _evaluate_policy(policy, item["graph"])
        if row["inputs_sha256"] != item["inputs_sha256"]:
            raise ValueError("Live graph and frozen split fingerprint disagree")
        rows.append({**{k: item[k] for k in ("size", "density", "index")}, **row})
    return rows


def _source_hashes():
    files = (
        "src/box_softmax.py", "src/neural_physarum_v2.py", "src/physical_observables.py",
        "experiments/run_neural_physarum_v2.py", "experiments/run_genfp.py", "src/physics.py",
        "src/material_coordinates.py", "src/datasets.py", "experiments/validate_candidate_ab.py",
        "experiments/run_genfp_factorized.py", "experiments/diagnose_genfp_history_scale.py",
    )
    return {name: sha256_file(ROOT / name) for name in files}


def run_seed(seed, device, output, *, reference_path, baseline_only=False, rungs=(1, 2, 3),
             observation_encoding="legacy", pointwise_gru=False, detach_physics_obs=False,
             backbone="gnn", physprop_mode="full"):
    det = enable_strict_determinism(seed)
    data = _load_data(device)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "schema": "neural_physarum_v2_linear_mvp_20261208",
        "seed": seed, "task": TASK, "device": str(device), "determinism": det,
        "variant": {"observation_encoding": observation_encoding, "pointwise_gru": pointwise_gru,
                    "detach_physics_obs": detach_physics_obs, "rungs": list(rungs),
                    "backbone": backbone, "physprop_mode": physprop_mode},
        "training": {
            "epochs": EPOCHS, "lr": LEARNING_RATE, "optimizer": "AdamW", "batch_size": BATCH_SIZE,
            "weight_decay": WEIGHT_DECAY, "gradient_clip": GRAD_CLIP,
            "rollout_steps": 15, "loss": "discounted_log_relative_objective",
            "discount_rho": RHO, "reference": "GenFP Unit T15",
            "reference_sha256": None if baseline_only else sha256_file(reference_path),
        },
        "splits": {
            "training_graphs": data["train"].batch_size, "selection_graphs": data["selection"].batch_size,
            "training_sha256": batch_fingerprint(data["train"]),
            "selection_sha256": batch_fingerprint(data["selection"]),
            **{name: [row["inputs_sha256"] for row in data[name]] for name in SPLITS},
        },
        "source_sha256": _source_hashes(),
    }
    if baseline_only:
        classical = _select_classical(data["selection"])
        metadata["classical_validation_selection"] = classical
        metadata["classical_evaluations"] = {}
        for key, perturb in (("state", False), ("perturb", True)):
            choice = classical[key]
            policy = ClassicalPhysarum(choice["alpha"], choice["mu"], perturb=perturb)
            metadata["classical_evaluations"][key] = {name: _evaluate_split(policy, data[name]) for name in SPLITS}
    else:
        refs = _read_references(data["train"], reference_path)
        metadata["models"], metadata["evaluations"] = {}, {}
        for rung in rungs:
            torch.manual_seed(seed * 100 + rung)
            model = NeuralPhysarumV2(rung, width=WIDTH, observation_encoding=observation_encoding,
                                     pointwise_gru=pointwise_gru, detach_physics_obs=detach_physics_obs,
                                     backbone=backbone, physprop_mode=physprop_mode,
                                     ).to(device=device, dtype=torch.float64)
            metadata["models"][str(rung)] = _train_one(model, data, refs, seed, output / f"rung{rung}")
            metadata["evaluations"][str(rung)] = {name: _evaluate_split(model, data[name]) for name in SPLITS}
            _write_json(output / f"rung{rung}" / "evaluation.json", metadata["evaluations"][str(rung)])
    _write_json(output / "protocol.json", metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline-only", action="store_true")
    mode.add_argument("--freeze-references", action="store_true")
    parser.add_argument("--references", type=Path)
    parser.add_argument("--encoding", choices=OBSERVATION_ENCODINGS, default="legacy")
    parser.add_argument("--rungs", nargs="+", type=int, choices=(1, 2, 3), default=[1, 2, 3])
    parser.add_argument("--pointwise-gru", action="store_true")
    parser.add_argument("--detach-physics-obs", action="store_true")
    parser.add_argument("--backbone", choices=BACKBONES, default="gnn")
    parser.add_argument("--physprop-mode", choices=PHYSPROP_MODES, default="full")
    args = parser.parse_args()
    if len(set(args.rungs)) != len(args.rungs) or (args.pointwise_gru and args.rungs != [3]):
        parser.error("Use distinct rungs, and only rung 3 for --pointwise-gru")
    if args.backbone == "physprop" and (args.rungs != [3] or args.pointwise_gru or args.encoding != "bounded"):
        parser.error("PhysProp requires only rung 3 with bounded observations and shared GRU")
    if args.backbone == "gnn" and args.physprop_mode != "full":
        parser.error("PhysProp modes require --backbone physprop")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.set_num_threads(1)
    if args.freeze_references:
        from experiments.run_genfp_factorized import _load_suite_a_train_val

        enable_strict_determinism(args.seed)
        train, _ = _load_suite_a_train_val(device)
        _freeze_references(train, args.out_dir / "unit_references.json")
    else:
        if not args.baseline_only and args.references is None:
            parser.error("--references is required for neural training")
        run_seed(args.seed, device, args.out_dir, reference_path=args.references, baseline_only=args.baseline_only,
                 rungs=args.rungs, observation_encoding=args.encoding, pointwise_gru=args.pointwise_gru,
                 detach_physics_obs=args.detach_physics_obs, backbone=args.backbone, physprop_mode=args.physprop_mode)


if __name__ == "__main__":
    main()

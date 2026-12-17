"""Matched synthetic water training and frozen T15 assessment for the receiver GNN."""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import fmean
import time

import numpy as np
import torch

from benchmark_np_water_anchors import ANCHORS, anchor_loss, water_score
import run_genfp as datasets
from run_neural_physarum_v2 import BATCH_SIZE, GRAD_CLIP, LEARNING_RATE, WEIGHT_DECAY, _chunks, _write_json
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file, sha256_tensors
from src.genfp_receiver_gnn import ReceiverGNN
from src.hanoi_hydraulics import track_gga_calls
from src.neural_physarum_v2 import rollout, uniform_native_shares
from src.physical_observables import prepare_topology
from src.transport_feedback import HydraulicTransportFeedback
from train_np_water_anchors import SERVICE_TOL_M


TASKS = (0., .5)
SEEDS = (0, 1)
EPOCHS = 12
STEPS = 15
FIELDS = ("total", "nom_obj", "mean_n1_obj", "nom_max_deficit", "nom_diss_kw", "nom_head_pen")


def make_data(device):
    specs = datasets._split_specs("water", False)
    return {name: datasets.generate_synthetic_water_dataset(**specs[name], dtype=torch.float64).to(device)
            for name in ("train", "validation", "id", "ood42")}


class TaskPair:
    def __init__(self, graph, adapter):
        self.graph = graph
        self.n = graph.batch_size
        i = torch.arange(self.n, device=graph.lengths.device)
        self.combo = graph.slice(i.repeat(len(TASKS)))
        self.chart = adapter.coordinates(self.combo)
        self.single_chart = adapter.coordinates(graph)
        self.top = prepare_topology(self.combo)
        self.weights = self.chart.lengths.new_tensor(TASKS).repeat_interleave(self.n)
        self.adapters = tuple(replace(adapter, lambda_fail=w) for w in TASKS)

    def trajectory(self, model, *, callback=None):
        return rollout(model.bind(self.top, self.weights), self.chart, self.combo, steps=STEPS,
                       topology=self.top, perturb_at_step=callback)

    def score(self, shares, keys=("total",)):
        packs = [water_score(x, self.single_chart, self.graph, adapter)
                 for x, adapter in zip(shares.split(self.n), self.adapters, strict=True)]
        return {key: torch.cat([d[key] for d in packs]) for key in keys}


@torch.no_grad()
def reference(graph, adapter):
    values = []
    for batch in _chunks(graph, BATCH_SIZE):
        chart = adapter.coordinates(batch)
        scores = water_score(uniform_native_shares(chart), chart, batch, adapter)
        values.append(torch.stack((scores["nom_obj"], scores["total"])))
    refs = torch.cat(values, dim=1)
    if not (refs.isfinite().all() and (refs > 0).all()):
        raise FloatingPointError("Nonpositive or invalid reference objectives")
    return refs


def score_rows(scores, graph, *, fields=FIELDS):
    values = torch.stack([scores[k] for k in fields], dim=-1)
    if not values.isfinite().all() or not (scores["total"] > 0).all():
        raise FloatingPointError("Invalid exact terminal score")
    digests = [batch_fingerprint(g) for g in _chunks(graph, 1)]
    return [{"graph_sha256": h, "weight": w, **dict(zip(fields, v, strict=True))}
            for w, block in zip(TASKS, values.view(len(TASKS), graph.batch_size, -1).tolist(), strict=True)
            for h, v in zip(digests, block, strict=True)]


@torch.no_grad()
def assess(model, pairs, refs=None):
    costs, deficits, rows, solve_counts = [], [], [], []
    for pair in pairs:
        with track_gga_calls() as counts:
            trajectory = pair.trajectory(model)
        if (counts.nominal_calls, counts.n1_calls, counts.other_calls) != (STEPS, 0, 0):
            raise ValueError("Unexpected GGA schedule inside policy trajectory")
        solve_counts.append(counts.to_dict())
        scores = pair.score(trajectory.shares[-1], FIELDS)
        costs.append(scores["total"].view(len(TASKS), pair.n))
        deficits.append(scores["nom_max_deficit"].view(len(TASKS), pair.n))
        rows.extend(score_rows(scores, pair.graph))
    values = torch.cat(costs, dim=1)
    shortfall = torch.cat(deficits, dim=1)
    counts = (shortfall <= SERVICE_TOL_M).sum(dim=1).tolist()
    log_ratios = (values.log() - refs.log()).mean(dim=1).tolist() if refs is not None else None
    return {"service": counts, "mean_log_ratio": log_ratios, "mean_cost_all": values.mean(dim=1).tolist(),
            "rows": rows, "adapt_gga": solve_counts}


def run(args):
    started = time.perf_counter()
    torch.set_num_threads(1)
    enable_strict_determinism(args.seed * 100 + 3)
    device = torch.device(args.device)
    adapter = HydraulicTransportFeedback()
    data = make_data(device)
    refs = {k: reference(data[k], adapter) for k in ("train", "validation")}
    train, val = data["train"], data["validation"]
    val_batches = [TaskPair(g, adapter) for g in _chunks(val, BATCH_SIZE)]
    model = ReceiverGNN(args.mode).to(device=device, dtype=torch.float64)
    initial_sha = sha256_tensors(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    order_rng = np.random.default_rng(args.seed)
    order_log = []
    args.out.mkdir(parents=True, exist_ok=False)
    best, best_epoch, history = None, None, []
    for epoch in range(EPOCHS + 1):
        start_epoch = time.perf_counter()
        losses = []
        if epoch:
            model.train()
            order = order_rng.permutation(train.batch_size).tolist()
            order_log.append(order)
            for start in range(0, train.batch_size, BATCH_SIZE):
                idx = torch.tensor(order[start:start+BATCH_SIZE], device=device)
                pair = TaskPair(train.slice(idx), adapter)
                opt.zero_grad(set_to_none=True)
                trajectory = pair.trajectory(model)
                scores = torch.stack([pair.score(trajectory.shares[t])["total"] for t in ANCHORS])
                loss = anchor_loss(scores / refs["train"][:, idx].flatten())
                if not loss.isfinite():
                    raise FloatingPointError("Nonfinite paired training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP, error_if_nonfinite=True)
                opt.step()
                losses.append(loss.item())
        model.eval()
        val_result = assess(model, val_batches, refs["validation"])
        key = (-sum(val_result["service"]), fmean(val_result["mean_log_ratio"]))
        if best is None or key < best:
            best, best_epoch = key, epoch
            torch.save(model.state_dict(), args.out / "best.pt")
        stats = {"epoch": epoch, "service": val_result["service"], "mean_log_ratio": val_result["mean_log_ratio"],
                 "train_loss": fmean(losses) if losses else None, "seconds": time.perf_counter() - start_epoch}
        history.append(stats)
        _write_json(args.out / "history.json", history)
        print(f"{args.mode} seed={args.seed} epoch={epoch}/{EPOCHS} service={stats['service']} "
              f"log={stats['mean_log_ratio']} best={best_epoch} seconds={stats['seconds']:.1f}", flush=True)
    ckpt = args.out / "best.pt"
    model.load_state_dict(torch.load(ckpt, weights_only=True, map_location=device), strict=True)
    evaluations = {k: assess(model, [TaskPair(g, adapter) for g in _chunks(data[k], BATCH_SIZE)])
                   for k in ("id", "ood42")}
    _write_json(args.out / "run.json", {"seed": args.seed, "mode": args.mode, "tasks": TASKS,
                                     "initial_sha256": initial_sha, "checkpoint_sha256": sha256_file(ckpt),
                                     "source_sha256": sha256_file(Path(__file__)),
                                     "parameter_count": sum(p.numel() for p in model.parameters()),
                                     "best_epoch": best_epoch, "history": history, "batch_order": order_log,
                                     "data_sha256": {k: batch_fingerprint(g) for k, g in data.items()},
                                     "evaluations": evaluations, "seconds": time.perf_counter() - started})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mean", "compare"), required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())

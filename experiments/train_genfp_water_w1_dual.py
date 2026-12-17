"""D0/D1: W1 load-observation ablation under paired nominal and N-1 tasks."""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import fmean, median
from time import perf_counter

import numpy as np
import torch

from benchmark_np_water_anchors import ANCHORS, anchor_loss, water_score
from run_genfp_water_w1 import gate as nominal_gate, verify_panels
from run_neural_physarum_v2 import BATCH_SIZE, GRAD_CLIP, LEARNING_RATE, WEIGHT_DECAY, _chunks, _write_json
from src.determinism import enable_strict_determinism, sha256_file, sha256_tensors
from src.genfp_water_load_observation import WaterLoadMean
from src.hanoi_hydraulics import track_gga_calls
from src.neural_physarum_v2 import rollout, uniform_native_shares
from src.physical_observables import prepare_topology
from train_genfp_boundary_heads import SERVICE_TOL_M, STEPS
from train_genfp_receiver_gnn import TaskPair
from water_boundary_head_pair import ADAPTER


WEIGHTS = (0., .5)
ARMS = ("zero", "probe")
EPOCHS = 24
W1_HASHES = {
    "probe": ("f595e978a447fa9c2121f1f7628435798252382036c0ab3b093f59fb3d907357",
              "8edb25354aa517ee93012c6e2445c101b6cb2984ee75389e78de7bf1e4d602d1"),
    "zero": ("93c3a34e14254e8fbdee1a7b0b24b35ec88959af4df28ace8e53c93765634f7d",
             "05c3f74f04c301c2bc7382654b07e4ac7c03766cc32601d88b49ab6680a490c9"),
}


class DualCase:
    def __init__(self, graph, weight):
        self.graph = graph
        self.adapter = replace(ADAPTER, lambda_fail=weight)
        self.chart = self.adapter.coordinates(graph)
        self.topology = prepare_topology(graph)

    def trace(self, model):
        return rollout(model.bind_graph(self.graph, self.topology, self.adapter.lambda_fail),
                       self.chart, self.graph, topology=self.topology, steps=STEPS)

    def score(self, shares):
        return water_score(shares, self.chart, self.graph, self.adapter)

    @property
    def fault_count(self):
        return (self.graph.non_bridge_mask & self.graph.edge_mask).sum(-1)


def make_model(arm, device, *, dual=True):
    return WaterLoadMean(enabled=arm == "probe", allow_dual_task=dual).double().to(device)


def archived_model(root, arm, seed, device, *, dual):
    path = root / f"{arm}{seed}" / "e24.pt"
    if sha256_file(path) != W1_HASHES[arm][seed]:
        raise ValueError(f"Archived W1 checkpoint changed: {path}")
    model = make_model(arm, device, dual=dual)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()


def demand_ledger(case, model, calls, *, policy, anchors=1):
    graph = case.graph
    fault = int(case.fault_count.sum()) if case.adapter.lambda_fail else 0
    extras = model.bind_graph(graph, case.topology, case.adapter.lambda_fail).ids.numel()
    expected = ((STEPS, STEPS * graph.batch_size, 0, 0, STEPS * bool(extras), STEPS * extras)
                if policy else (anchors, anchors * graph.batch_size, anchors * bool(fault),
                                anchors * fault, 0, 0))
    keys = ("nominal_calls", "nominal_batch_scenarios", "n1_calls", "n1_batch_scenarios",
            "other_calls", "other_batch_scenarios")
    observed = tuple(getattr(calls, key) for key in keys)
    counts = tuple(v * graph.num_scenarios if i % 2 else v for i, v in enumerate(expected))
    if observed != counts:
        raise ValueError(f"Unexpected {'policy' if policy else 'score'} GGA ledger: {observed} != {counts}")


@torch.no_grad()
def references(graph):
    values = []
    for weight in WEIGHTS:
        part = []
        for g in _chunks(graph, BATCH_SIZE):
            case = DualCase(g, weight)
            part.append(case.score(uniform_native_shares(case.chart))["total"])
        v = torch.cat(part)
        if not (v.isfinite() & (v > 0)).all():
            raise FloatingPointError("Invalid initial reference objective")
        values.append(v)
    return torch.stack(values)


def schedule(seed):
    rng = np.random.default_rng(7121 + seed)
    epochs = []
    exposure = np.zeros((2, 2, 64), dtype=np.int64)
    for epoch in range(EPOCHS):
        if not epoch % 2:
            halves = rng.permutation(64).reshape(2, 32)
        assigned = halves if not epoch % 2 else halves[::-1]
        order = []
        for i in range(0, 32, BATCH_SIZE):
            for task in (0, 1) if (i // BATCH_SIZE + epoch) % 2 == 0 else (1, 0):
                ids = assigned[task, i:i + BATCH_SIZE]
                for head in (0, 1):
                    order.append((head, task, ids.tolist()))
                    exposure[head, task, ids] += 1
        if len(order) != 16:
            raise ValueError("Expected 16 paired updates per epoch")
        for head in (0, 1):
            assigned_once = sorted(j for h, _, ids in order if h == head for j in ids)
            if assigned_once != list(range(64)):
                raise ValueError("Each head must expose all 64 topologies once per epoch")
        epochs.append(order)
    if not (exposure == 12).all():
        raise ValueError("Nominal and N-1 exposure must each be 12 per topology and head")
    return epochs


def loss_at_anchors(case, trace, reference):
    values = torch.stack([case.score(trace.shares[t])["total"] for t in ANCHORS])
    loss = anchor_loss(values / reference)
    if not loss.isfinite():
        raise FloatingPointError("Nonfinite D1 training objective")
    return loss


@torch.no_grad()
def validate(model, cases, reference):
    cells = []
    for head, by_task in enumerate(cases):
        for task, chunks in enumerate(by_task):
            scores = [case.score(case.trace(model).shares[-1]) for case in chunks]
            costs = torch.cat([r["total"] for r in scores])
            deficit = torch.cat([r["nom_max_deficit"] for r in scores])
            if not (costs.isfinite() & (costs > 0) & deficit.isfinite()).all():
                raise FloatingPointError("Invalid D1 validation scores")
            cells.append({"head": head, "weight": WEIGHTS[task], "n": costs.numel(),
                          "service": int((deficit <= SERVICE_TOL_M).sum()),
                          "log_ratio": (costs.log() - reference[head][task].log()).mean().item()})
    return cells


def exact(old, new):
    torch.testing.assert_close(old, new, rtol=0., atol=0.)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def gate(args, data, device):
    nominal_gate(args.panels, device)
    checked = []
    for head, graph in enumerate(data["validation"]):
        graph = graph.slice(slice(0, 3))
        initial = DualCase(graph, 0.)
        for arm in ARMS:
            for seed in (0, 1):
                old = archived_model(args.archive, arm, seed, device, dual=False)
                new = archived_model(args.archive, arm, seed, device, dual=True)
                with torch.no_grad():
                    a, b = initial.trace(old), initial.trace(new)
                    exact(torch.stack(a.shares), torch.stack(b.shares))
                    exact(torch.stack(a.actions), torch.stack(b.actions))
                    exact(initial.score(a.shares[-1])["total"], initial.score(b.shares[-1])["total"])
                try:
                    old.bind_graph(graph, initial.topology, .5)
                except ValueError:
                    pass
                else:
                    raise ValueError("Legacy W1 entry accepted the dual task")
                checked.append((head, arm, seed))
        case = DualCase(graph, .5)
        model = make_model("probe", device)
        with track_gga_calls() as policy:
            trace = case.trace(model)
        demand_ledger(case, model, policy, policy=True)
        for x in trace.shares:
            case.chart.require_feasible(x, atol=1e-12)
        x = trace.shares[-1]
        with track_gga_calls() as score:
            values = case.score(x)
        demand_ledger(case, model, score, policy=False)
        pair = TaskPair(graph, case.adapter)
        paired = pair.score(torch.cat((x, x)), ("total", "mean_n1_obj", "nom_max_deficit"))
        for name, value in paired.items():
            torch.testing.assert_close(values[name], value[graph.batch_size:], atol=1e-12, rtol=1e-12)
        exact(values["total"], values["nom_obj"] + .5 * values["mean_n1_obj"])
        values["total"].log().mean().backward()
        for name in ("edge_fault", "node_fault", "load_projection"):
            gradients = [p.grad for p in getattr(model, name).parameters()]
            nonzero = any(g is not None and bool(g.count_nonzero()) for g in gradients)
            if (not all(g is not None and bool(g.isfinite().all()) for g in gradients)
                    or nonzero != (bool(head) or name != "load_projection")):
                raise ValueError(f"Wrong gradient eligibility at head={head}: {name}")
        with torch.no_grad():
            flipped = DualCase(replace(graph, edge_index=graph.edge_index.flip(1)), .5)
            reverse = flipped.trace(model)
            torch.testing.assert_close(torch.stack(trace.shares), torch.stack(reverse.shares),
                                       atol=2e-10, rtol=2e-8)
    schedule(0)
    schedule(1)
    _write_json(args.out, {"device": str(device), "archived_exact_replays": checked,
                           "fault_weight": .5, "gate": "passed"})
    print(f"D0 {device}: {len(checked)} exact W1 replays, dual scores/gradients, orientation and call ledger passed",
          flush=True)


def benchmark(args, data, device):
    output = []
    for head, graphs in enumerate(data["train"]):
        graph = graphs.slice(slice(0, BATCH_SIZE))
        for task, weight in enumerate(WEIGHTS):
            case = DualCase(graph, weight)
            with torch.no_grad():
                ref = case.score(uniform_native_shares(case.chart))["total"]
            model = make_model("probe", device)
            samples = []
            for repeat in range(3):
                model.zero_grad(set_to_none=True)
                synchronize(device)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                tick = perf_counter()
                with track_gga_calls() as policy:
                    trace = case.trace(model)
                synchronize(device)
                after_policy = perf_counter()
                with track_gga_calls() as score:
                    loss = loss_at_anchors(case, trace, ref)
                synchronize(device)
                after_score = perf_counter()
                loss.backward()
                synchronize(device)
                after_back = perf_counter()
                demand_ledger(case, model, policy, policy=True)
                demand_ledger(case, model, score, policy=False, anchors=len(ANCHORS))
                samples.append({"policy_s": after_policy-tick, "score_s": after_score-after_policy,
                                "backward_s": after_back-after_score, "total_s": after_back-tick,
                                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
                                if device.type == "cuda" else None})
            output.append({"head": head, "task": task, "faults": int(case.fault_count.sum()),
                           "forward": policy.to_dict(), "anchors": score.to_dict(), "samples": samples,
                           "median_s": median(r["total_s"] for r in samples[1:])})
    estimate = EPOCHS * 4 * sum(r["median_s"] for r in output)
    _write_json(args.out, {"device": str(device), "cases": output,
                          "estimated_training_seconds_per_arm_excluding_validation": estimate,
                          "estimated_total_gpu_seconds_four_arms_excluding_validation": 4 * estimate})
    print(f"D0 benchmark: estimate {estimate:.1f} s of training per arm, plus validation", flush=True)


def train(args, data, device):
    started = perf_counter()
    epochs = schedule(args.seed)
    model = make_model(args.arm, device)
    initial = sha256_tensors(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    train_ref = [references(g) for g in data["train"]]
    val_ref = [references(g) for g in data["validation"]]
    val_cases = [[[DualCase(g, weight) for g in _chunks(head, BATCH_SIZE)]
                  for weight in WEIGHTS] for head in data["validation"]]
    args.out.mkdir(parents=True, exist_ok=False)
    history, best = [], None
    update_count = 0
    for epoch in range(EPOCHS + 1):
        tick = perf_counter()
        losses = []
        model.train()
        if epoch:
            for head, task, ids in epochs[epoch - 1]:
                ix = torch.tensor(ids, device=device)
                case = DualCase(data["train"][head].slice(ix), WEIGHTS[task])
                optimizer.zero_grad(set_to_none=True)
                loss = loss_at_anchors(case, case.trace(model), train_ref[head][task, ix])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP, error_if_nonfinite=True)
                optimizer.step()
                update_count += 1
                losses.append(loss.item())
        after_training = perf_counter()
        model.eval()
        cells = validate(model, val_cases, val_ref)
        key = (-sum(r["service"] for r in cells), fmean(r["log_ratio"] for r in cells))
        if epoch >= 20 and (best is None or key < best):
            best, best_epoch = key, epoch
            torch.save(model.state_dict(), args.out / "late_best.pt")
        record = {"epoch": epoch, "updates": update_count, "cells": cells, "selection": key,
                  "loss": fmean(losses) if losses else None, "train_s": after_training-tick,
                  "validation_s": perf_counter()-after_training}
        history.append(record)
        _write_json(args.out / "history.json", history)
        print(f"{args.arm}{args.seed} epoch {epoch:02d}/{EPOCHS} service {-key[0]} log-ratio {key[1]:.5f} "
              f"train={record['train_s']:.2f}s validation={record['validation_s']:.2f}s", flush=True)
    if update_count != 384 or (args.arm == "zero" and bool(model.load_projection.weight.count_nonzero())):
        raise ValueError("Wrong update count or zero slot changed")
    torch.save(model.state_dict(), args.out / "e24.pt")
    _write_json(args.out / "train.json", {"arm": args.arm, "seed": args.seed, "initial": initial,
                "panels": sha256_file(args.panels), "anchors": ANCHORS, "schedule": epochs,
                "exposure_per_topology_head": {"nominal": 12, "n1": 12, "original_W1_nominal": 24},
                "updates": update_count, "best_epoch": best_epoch, "history": history,
                "hash": {p: sha256_file(args.out / p) for p in ("e24.pt", "late_best.pt")},
                "reference_hashes": {"train": [sha256_tensors({"reference": r}) for r in train_ref],
                                     "validation": [sha256_tensors({"reference": r}) for r in val_ref]},
                "elapsed_s": perf_counter()-started})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("gate", "bench", "train"))
    p.add_argument("--panels", type=Path, required=True)
    p.add_argument("--archive", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--arm", choices=ARMS, default="probe")
    p.add_argument("--seed", type=int, choices=(0, 1), default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or (args.mode == "gate" and args.archive is None):
        p.error("Use a new output path and provide the archived checkpoints for D0")
    torch.set_num_threads(1)
    enable_strict_determinism(3 + 100 * args.seed)
    device = torch.device(args.device)
    data, _, _, _ = verify_panels(args.panels, device)
    if args.mode == "train" and any(g.batch_size != 64 for g in data["train"]):
        raise ValueError("D1 requires the 64-topology W1 training panel")
    {"gate": gate, "bench": benchmark, "train": train}[args.mode](args, data, device)


if __name__ == "__main__":
    main()

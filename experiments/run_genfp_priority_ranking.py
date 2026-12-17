"""Learn material order from equal feasible transfers and test it in closed loop."""

import argparse
from pathlib import Path
from statistics import fmean
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run_genfp_response_exchange import (
    BATCH_SIZE, MODES, TASK, WIDTH, _chart, _chunks, _load_data, _read_references,
    _score, _write_json, evaluate,
)
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file
from src.genfp_response_exchange import ResponseExchange, exchange_material
from src.neural_physarum_v2 import ClassicalPhysarum, rollout, uniform_native_shares
from src.physical_observables import observe, prepare_topology


LIMIT = 0.1
ANCHORS = (0, 5, 14)


def transfer_labels(graph, chart, x, rng):
    room = torch.minimum(x - chart.lower, chart.upper - x)
    possible = graph.edge_mask & (room >= 5e-6)
    graph_indices, donors, receivers = [], [], []
    for row, feasible in enumerate(possible.cpu().numpy()):
        edges = np.flatnonzero(feasible)
        a, b = np.triu_indices(len(edges), k=1)
        selected = rng.permutation(len(a))[:12]
        graph_indices.extend([row] * len(selected))
        donors.extend(edges[a[selected]])
        receivers.extend(edges[b[selected]])
    index, i, j = (torch.as_tensor(values, dtype=torch.long, device=x.device)
                   for values in (graph_indices, donors, receivers))
    if not len(index):
        raise ValueError("No admissible swaps in ranking batch")
    states = x[index]
    h = (0.2 * room[index, i].minimum(room[index, j])).clamp_max(0.01)
    delta = states.new_zeros(states.shape)
    batch_rows = torch.arange(len(index), device=x.device)
    delta[batch_rows, i] = -h
    delta[batch_rows, j] = h
    evaluation_graph = graph.slice(index.repeat(2))
    eval_chart = _chart(evaluation_graph)
    states = torch.cat((states + delta, states - delta))
    eval_chart.require_feasible(states, atol=1e-12)
    objective, fallback = _score(states, evaluation_graph, eval_chart)
    positive, negative = objective.chunk(2)
    diff = negative - positive
    use = diff.abs() > 1e-9 * positive.abs().maximum(negative.abs())
    return index[use], i[use], j[use], (diff[use] > 0), len(index), fallback


@torch.no_grad()
def freeze_states(batch, seed):
    rng = np.random.default_rng(seed)
    entries = []
    for graph in _chunks(batch, BATCH_SIZE):
        chart, topology = _chart(graph), prepare_topology(graph)
        baseline = ClassicalPhysarum(alpha=1.0, mu=0.2, perturb=True)
        shared = rollout(baseline, chart, graph, steps=ANCHORS[-1], topology=topology)
        for step in ANCHORS:
            x = shared.shares[step]
            fields = observe(x, chart, graph, topology, perturb=True, encoding="bounded", response_events=True)
            labels = transfer_labels(graph, chart, x, rng)
            if len(labels[0]):
                entries.append((fields, topology, labels))
    return entries


def ranking_metrics(model, entry):
    fields, topology, (index, i, j, target, _, _) = entry
    priority, _ = model(fields, topology)
    difference = priority[index, j] - priority[index, i]
    loss = F.binary_cross_entropy_with_logits(difference, target.to(difference), reduction="sum")
    correct = ((difference > 0) == target) & (difference != 0)
    return loss, correct.sum(), len(index)


def fit(mode, seed, train, selection, epochs, output, device):
    enable_strict_determinism(seed)
    model = ResponseExchange(mode, width=WIDTH).to(device)
    initial = {name: value.clone() for name, value in model.state_dict().items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    path = output / f"{mode}.pt"
    best = float("inf")
    history = []
    for epoch in range(epochs + 1):
        model.train()
        if epoch:
            for index in rng.permutation(len(train)):
                optimizer.zero_grad(set_to_none=True)
                loss, _, count = ranking_metrics(model, train[index])
                (loss / count).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
        model.eval()
        with torch.no_grad():
            rows = [ranking_metrics(model, entry) for entry in selection]
        count = sum(row[2] for row in rows)
        loss = float(sum(row[0] for row in rows) / count)
        accuracy = int(sum(row[1] for row in rows)) / count
        if not np.isfinite(loss):
            raise FloatingPointError("Non-finite ranking validation loss")
        history.append({"epoch": epoch, "selection_loss": loss, "selection_direction_accuracy": accuracy})
        if loss < best:
            best = loss
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "pooling": mode,
                        "width": WIDTH, "seed": seed}, path)
        print(f"{mode} seed={seed} epoch={epoch} selection_order={accuracy:.5f}", flush=True)
    saved = torch.load(path, weights_only=True, map_location=device)
    model.load_state_dict(saved["state_dict"])
    return model, initial, {"history": history, "epoch": saved["epoch"], "checkpoint_sha256": sha256_file(path)}


def chart_priority(priority, mask):
    centered = priority - (priority * mask).sum(-1, keepdim=True) / mask.sum(-1, keepdim=True)
    centered = torch.where(mask, centered, 0.0)
    rms = (centered.square().sum(-1, keepdim=True) / mask.sum(-1, keepdim=True)).sqrt()
    return centered / torch.where(rms > 1e-8, rms, 1.0)


class FixedLimitPolicy:
    def __init__(self, model):
        self.model = model

    def __call__(self, fields, topology):
        p, rho = self.model(fields, topology)
        return chart_priority(p, topology.edge_mask), torch.ones_like(rho)


def offline_oracle(items):
    results = []
    for item in items:
        graph = item["graph"]
        chart = _chart(graph)
        shares = uniform_native_shares(chart)
        row = {"inputs_sha256": batch_fingerprint(graph), "density": item["density"], "horizon": {}}
        for t in range(1, 16):
            frozen = shares.detach().requires_grad_(True)
            objective, _ = _score(frozen, graph, chart)
            priority = -(torch.autograd.grad(objective.log().sum(), frozen)[0])
            with torch.no_grad():
                step = exchange_material(shares, chart_priority(priority, chart.edge_mask),
                                         shares.new_ones(1), chart, limit=LIMIT)
                shares = step.shares
                if t in (1, 5, 15):
                    score, _ = _score(shares, graph, chart)
                    row["horizon"][str(t)] = {"objective": score.item(),
                                               "material_traded": step.transfers.sum().item()}
        results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--oracle", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive epochs and distinct seeds")
    torch.set_num_threads(1)
    enable_strict_determinism(0)
    device = torch.device(args.device)
    data = _load_data(device)
    _read_references(data["train"], args.references)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    splits = ("regression_48", "fresh_iid_48")
    run = {"limit": LIMIT, "anchors": ANCHORS, "task": TASK, "torch": torch.__version__,
           "dataset_sha256": {split: batch_fingerprint(data[split]) for split in ("train", "selection")},
           "reference_sha256": sha256_file(args.references),
           "source_sha256": {path: sha256_file(Path(path)) for path in (
               "experiments/run_genfp_priority_ranking.py", "experiments/run_genfp_response_exchange.py",
               "src/genfp_response_exchange.py", "src/physical_observables.py", "src/physics.py")}}
    _write_json(args.out_dir / "protocol.json", run)
    if args.oracle:
        for split in splits:
            rows = offline_oracle(data[split])
            _write_json(args.out_dir / f"oracle_{split}.json", rows)
        return

    train, selection = freeze_states(data["train"], 3109), freeze_states(data["selection"], 3209)
    run["label_counts"] = {
        split: {"kept": sum(len(entry[-1][0]) for entry in entries),
                "nominal_scores": 2 * sum(entry[-1][4] for entry in entries),
                "direct_fault_fallbacks": sum(entry[-1][5] for entry in entries)}
        for split, entries in (("train", train), ("selection", selection))
    }
    _write_json(args.out_dir / "protocol.json", run)
    models = {}
    for seed in args.seeds:
        directory = args.out_dir / f"seed{seed}"
        directory.mkdir()
        metrics = {}
        shared = None
        for mode in MODES:
            model, initial, row = fit(mode, seed, train, selection, args.epochs, directory, device)
            if shared is None:
                shared = initial
            elif not all(torch.equal(initial[key], shared[key]) for key in initial):
                raise ValueError("Pooling comparison must use identical initialization")
            metrics[mode] = row
            models[f"{mode}_{seed}"] = FixedLimitPolicy(model)
        _write_json(directory / "training.json", metrics)
    for split in splits:
        rows = evaluate(data[split], models, limit=LIMIT)
        _write_json(args.out_dir / f"{split}.json", rows)


if __name__ == "__main__":
    main()

"""Paired linear mechanism test for GenFP response pooling."""

import argparse
from pathlib import Path
from statistics import fmean
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run_neural_physarum_v2 import (
    TASK, _chart, _chunks, _load_data, _read_references, _score, _write_json,
)
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file
from src.genfp_response_exchange import ResponseExchange, rollout_response_exchange
from src.neural_physarum_v2 import ClassicalPhysarum, rollout, uniform_native_shares
from src.physical_observables import observe, prepare_topology


MODES = ("summary", "event")
STEPS = 15
BATCH_SIZE = 8
WIDTH = 32


def train(mode, seed, data, reference, epochs, output):
    enable_strict_determinism(seed)
    model = ResponseExchange(mode, width=WIDTH).to(reference.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    initial = {name: value.detach().clone() for name, value in model.state_dict().items()}
    validation = [(g, _chart(g), prepare_topology(g)) for g in _chunks(data["selection"], BATCH_SIZE)]
    checkpoint = output / f"{mode}.pt"
    best, history = float("inf"), []
    start_time = time.perf_counter()
    for epoch in range(epochs + 1):
        losses = []
        if epoch:
            model.train()
            order = rng.permutation(data["train"].batch_size)
            for start in range(0, len(order), BATCH_SIZE):
                index = torch.as_tensor(order[start:start + BATCH_SIZE], device=reference.device)
                graph = data["train"].slice(index)
                chart = _chart(graph)
                optimizer.zero_grad(set_to_none=True)
                states = rollout_response_exchange(model, chart, graph, steps=STEPS)
                objective, _ = _score(states.shares[-1], graph, chart)
                loss = (objective / reference[index]).log().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"{mode} seed {seed} epoch {epoch}: nonfinite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            scores = []
            for graph, chart, topology in validation:
                states = rollout_response_exchange(model, chart, graph, steps=STEPS, topology=topology)
                scores.extend(_score(states.shares[-1], graph, chart)[0].tolist())
        value = fmean(scores)
        if not np.isfinite(value):
            raise FloatingPointError(f"{mode} seed {seed} epoch {epoch}: nonfinite validation")
        history.append({"epoch": epoch, "selection_t15": value, "loss": fmean(losses) if losses else None,
                        "elapsed_seconds": time.perf_counter() - start_time})
        if value < best:
            best = value
            torch.save({"seed": seed, "pooling": mode, "epoch": epoch, "width": WIDTH,
                        "state_dict": model.state_dict()}, checkpoint)
        _write_json(output / f"{mode}_history.json", history)
        print(f"{mode} seed={seed} epoch={epoch} selection={value:.9g}", flush=True)
    saved = torch.load(checkpoint, weights_only=True, map_location=reference.device)
    model.load_state_dict(saved["state_dict"])
    return model, initial, {"checkpoint_sha256": sha256_file(checkpoint), "epoch": saved["epoch"],
                            "selection_t15": best, "optimization_steps": epochs * len(range(0, len(reference), BATCH_SIZE)),
                            "parameters": sum(p.numel() for p in model.parameters())}


def direction_tests(graph, chart, topology, models, index):
    baseline = ClassicalPhysarum(alpha=1.0, mu=0.2, perturb=True)
    common = rollout(baseline, chart, graph, steps=14, topology=topology)
    rng = np.random.default_rng(index + 119)
    result = []
    for t in (0, 5, 14):
        x = common.shares[t]
        room = torch.minimum(x - chart.lower, chart.upper - x)[0]
        possible = (graph.edge_mask[0] & (room >= 5e-6)).nonzero().flatten()
        pairs = torch.combinations(possible, r=2)
        if not len(pairs):
            continue
        sample = torch.as_tensor(rng.permutation(len(pairs))[:12], device=x.device)
        i, j = pairs[sample].T
        h = torch.minimum(0.2 * torch.minimum(room[i], room[j]), x.new_tensor(0.01))
        num = len(i)
        idx = torch.arange(num, device=x.device)
        delta = x.new_zeros((num, x.size(1)))
        delta[idx, i] = -h
        delta[idx, j] = h
        stacked = torch.cat((x + delta, x - delta), dim=0)
        repeated = graph.slice(i.new_zeros(2 * num))
        repeated_chart = _chart(repeated)
        repeated_chart.require_feasible(stacked, atol=1e-12)
        scores, fallbacks = _score(stacked, repeated, repeated_chart)
        minus_plus = scores[num:] - scores[:num]
        tie = minus_plus.abs() <= 1e-9 * scores.view(2, num).abs().amax(0)
        fields = observe(x, chart, graph, topology, perturb=True, encoding="bounded", response_events=True)
        reference, base_fallbacks = _score(x, graph, chart)
        verdicts = {}
        for name, model in models.items():
            p, _ = model(fields, topology)
            choice = p[0, j] - p[0, i]
            taken = torch.where(choice > 0, scores[:num], torch.where(choice < 0, scores[num:], reference))
            verdicts[name] = {"correct": ((choice.sign() == minus_plus.sign()) & ~tie).sum().item(),
                              "priority_ties": (choice == 0).sum().item(),
                              "mean_gain_per_share": ((reference - taken) / h).mean().item()}
        result.append({"state": t, "pairs": num, "target_ties": tie.sum().item(), "score_solves": 2 * num + 1,
                       "direct_fault_solves": fallbacks + base_fallbacks, "results": verdicts})
    return result


@torch.no_grad()
def evaluate(items, models, *, limit=1.0):
    rows = []
    for row_index, item in enumerate(items):
        graph = item["graph"]
        fingerprint = batch_fingerprint(graph)
        if fingerprint != item["inputs_sha256"]:
            raise ValueError("Evaluation graph does not match its frozen fingerprint")
        chart, topology = _chart(graph), prepare_topology(graph)
        start = uniform_native_shares(chart)
        baseline, _ = _score(start, graph, chart)
        measurements = {}
        for name, model in models.items():
            if start.is_cuda:
                torch.cuda.synchronize(start.device)
            begin = time.perf_counter()
            trace = rollout_response_exchange(model, chart, graph, steps=STEPS, topology=topology,
                                              initial=start, limit=limit)
            if start.is_cuda:
                torch.cuda.synchronize(start.device)
            measurements[name] = {"adaptation_seconds": time.perf_counter() - begin,
                                  "nominal_adaptation_solves": STEPS, "horizon": {}}
            for t in (5, 15):
                objective, fallbacks = _score(trace.shares[t], graph, chart)
                x, step = trace.shares[t], trace.steps[t - 1]
                chart.require_feasible(x, atol=1e-12)
                measurements[name]["horizon"][str(t)] = {
                    "objective": objective.item(), "score_nominal_solves": 1,
                    "score_direct_fault_solves": fallbacks, "budget_residual": (x.sum() - 1).abs().item(),
                    "turnover": 0.5 * (x - trace.shares[t - 1]).abs().sum().item(),
                    "material_traded": step.transfers.sum().item(),
                }
        rows.append({"index": item["index"], "size": item["size"], "density": item["density"],
                     "inputs_sha256": fingerprint, "initial_objective": baseline.item(), "rollout": measurements,
                     "direction": direction_tests(graph, chart, topology, models, row_index)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, choices=range(5), required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Expected at least one training epoch")
    torch.set_num_threads(1)
    enable_strict_determinism(args.seed)
    device = torch.device(args.device)
    data = _load_data(device)
    reference = _read_references(data["train"], args.references)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    models, training = {}, {}
    first_initial = None
    for mode in MODES:
        model, initial, record = train(mode, args.seed, data, reference, args.epochs, args.out_dir)
        if first_initial is None:
            first_initial = initial
        elif not all(torch.equal(first_initial[name], item) for name, item in initial.items()):
            raise RuntimeError("Pooling comparison must start from identical model weights")
        models[mode] = model
        training[mode] = record
    paths = ["src/physical_observables.py", "src/genfp_response_exchange.py", "src/physics.py",
             "experiments/run_neural_physarum_v2.py", "experiments/run_genfp_response_exchange.py"]
    result = {"task": TASK, "torch": torch.__version__, "device": str(device),
              "seed": args.seed, "epochs": args.epochs, "batch_size": BATCH_SIZE, "training": training,
              "source_sha256": {p: sha256_file(Path(p)) for p in paths},
              "dataset_sha256": {k: batch_fingerprint(data[k]) for k in ("train", "selection")},
              "reference_sha256": sha256_file(args.references), "splits": {}}
    for split in ("regression_48", "fresh_iid_48"):
        result["splits"][split] = evaluate(data[split], models)
        _write_json(args.out_dir / "results.json", result)


if __name__ == "__main__":
    main()

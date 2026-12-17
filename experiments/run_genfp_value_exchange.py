"""Test calibrated material values on fixed and learned linear design trajectories."""

import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run_genfp_priority_ranking import ANCHORS, LIMIT, FixedLimitPolicy, chart_priority
from experiments.run_genfp_response_exchange import BATCH_SIZE, TASK, _chart, _chunks, _load_data, _read_references
from experiments.run_neural_physarum_v2 import _score, _score_components, _write_json
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file
from src.genfp_response_exchange import ResponseExchange, exchange_material, rollout_response_exchange
from src.neural_physarum_v2 import ClassicalPhysarum, rollout, uniform_native_shares
from src.physical_observables import observe, prepare_topology


STEPS = 15
EPOCHS = 6
TARGET_FRACTION = 0.9
SPLITS = ("regression_48", "fresh_iid_48")


def value_label(x, graph, chart):
    with torch.enable_grad():
        state = x.detach().requires_grad_()
        objective, _ = _score(state, graph, chart)
        gradient, = torch.autograd.grad(objective.log().sum(), state)
    if not torch.isfinite(gradient).all():
        raise FloatingPointError("Invalid scoring gradient")
    return chart_priority(-gradient, chart.edge_mask)


@torch.no_grad()
def collect(batch, model=None):
    samples = []
    for graph in _chunks(batch, BATCH_SIZE):
        chart, topology = _chart(graph), prepare_topology(graph)
        if model is None:
            collector = ClassicalPhysarum(alpha=1.0, mu=0.2, perturb=True)
            trace = rollout(collector, chart, graph, steps=ANCHORS[-1], topology=topology)
        else:
            trace = rollout_response_exchange(FixedLimitPolicy(model), chart, graph,
                                              steps=ANCHORS[-1], topology=topology, limit=LIMIT)
        for t in ANCHORS:
            x = trace.shares[t]
            chart.require_feasible(x, atol=1e-12)
            fields = observe(x, chart, graph, topology, perturb=True, encoding="bounded", response_events=True)
            samples.append((fields, topology, value_label(x, graph, chart)))
    return samples


def value_loss(model, sample):
    fields, topology, target = sample
    p, _ = model(fields, topology)
    mask = topology.edge_mask
    count = mask.sum(-1, keepdim=True)
    center = (p * mask).sum(-1, keepdim=True) / count
    error = torch.where(mask, (p - center) - target.to(p), 0)
    return (error.square().sum(-1) / count.squeeze(-1)).mean()


def fit(model, samples, optimizer, rng, round_number, mode):
    history = []
    model.train()
    for epoch in range(1, EPOCHS + 1):
        cumulative = 0.0
        for index in rng.permutation(len(samples)):
            optimizer.zero_grad(set_to_none=True)
            loss = value_loss(model, samples[index])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            cumulative += loss.item()
        average = cumulative / len(samples)
        history.append(average)
        print(f"{mode} round={round_number} epoch={epoch} train_mse={average:.5f}", flush=True)
    model.eval()
    return history


def numerical_score(x, graph, chart):
    chart.require_feasible(x, atol=1e-12)
    nominal, average_fault, fallback = _score_components(x, graph, chart)
    nominal, fault = nominal.item(), average_fault.item()
    weight = TASK["lambda_fail"]
    return {"objective": (1 - weight) * nominal + weight * fault,
            "nominal": nominal, "fault_mean": fault, "direct_fault_solves": fallback}


def graph_target(initial, reference):
    return initial - TARGET_FRACTION * max(initial - reference, 0.0)


@torch.no_grad()
def evaluate_policy(graph, chart, topology, model, start, initial, target):
    policy = FixedLimitPolicy(model)
    x, delivered = start, start
    history = [initial]
    best = 0
    hit = None
    for t in range(STEPS + 1):
        score = history[t]["objective"]
        if score < history[best]["objective"]:
            best, delivered = t, x
        if score <= target + 1e-10 * initial["objective"]:
            hit, delivered = t, x
            break
        if t < STEPS:
            fields = observe(x, chart, graph, topology, perturb=True, encoding="bounded", response_events=True)
            p, rho = policy(fields, topology)
            step = exchange_material(x, p, rho, chart, limit=LIMIT)
            x = step.shares
            row = numerical_score(x, graph, chart)
            history.append({**row, "traded": step.transfers.sum().item()})
    delivery = best if hit is None else hit
    return {"first_hit": hit, "delivery_step": delivery, "delivered": history[delivery],
            "shares": delivered[chart.edge_mask].tolist(), "score_history": history,
            "nominal_state_solves": len(history) - 1, "nominal_scoring_solves": len(history),
            "direct_fault_scoring_solves": sum(row["direct_fault_solves"] for row in history)}


@torch.no_grad()
def evaluate(items, references, models):
    rows = []
    if len(references) != len(items):
        raise ValueError("Reference split size mismatch")
    for item, ref in zip(items, references, strict=True):
        graph = item["graph"]
        digest = batch_fingerprint(graph)
        if digest != item["inputs_sha256"] or digest != ref["inputs_sha256"]:
            raise ValueError("Reference must use the identical graph and scoring task")
        chart, topology = _chart(graph), prepare_topology(graph)
        x0 = uniform_native_shares(chart)
        initial = numerical_score(x0, graph, chart)
        reference = ref["horizon"]["15"]["objective"]
        target = graph_target(initial["objective"], reference)
        methods = {key: evaluate_policy(graph, chart, topology, model, x0, initial, target)
                   for key, model in models.items()}
        rows.append({"inputs_sha256": digest, "density": item["density"], "size": item["size"],
                     "target": target, "reference": reference, "initial": initial, "methods": methods})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=range(5))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--references", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    provenance = enable_strict_determinism(args.seed)
    device = torch.device(args.device)
    data = _load_data(device)
    _read_references(data["train"], args.references)
    archive = json.loads((args.prior / "oracle" / "protocol.json").read_text())
    if archive["task"] != TASK or archive["limit"] != LIMIT:
        raise ValueError("Frozen reference objective or limit mismatch")
    refs = {split: json.loads((args.prior / "oracle" / f"oracle_{split}.json").read_text()) for split in SPLITS}
    for split in SPLITS:
        if [ref["inputs_sha256"] for ref in refs[split]] != [item["inputs_sha256"] for item in data[split]]:
            raise ValueError(f"Reference graph list mismatch for {split}")
    old_path = args.prior / "rank" / f"seed{args.seed}" / "summary.pt"
    saved = torch.load(old_path, weights_only=True, map_location=device)
    if saved["seed"] != args.seed or saved["pooling"] != "summary":
        raise ValueError("Frozen ranking checkpoint mismatch")
    ranking = ResponseExchange("summary", width=saved["width"]).to(device).eval()
    ranking.load_state_dict(saved["state_dict"])

    args.out_dir.mkdir(parents=True, exist_ok=False)
    record = {"task": TASK, "limit": LIMIT, "epochs_per_round": EPOCHS, "anchors": ANCHORS, "steps": STEPS,
              "target_fraction": TARGET_FRACTION, "initial_checkpoint_sha256": sha256_file(old_path),
              "train_sha256": batch_fingerprint(data["train"]), "provenance": provenance, "training": {},
              "score_protocol_sha256": sha256_file(Path("experiments/run_neural_physarum_v2.py")),
              "reference_sha256": {split: sha256_file(args.prior / "oracle" / f"oracle_{split}.json") for split in SPLITS},
              "script_sha256": sha256_file(Path(__file__))}
    _write_json(args.out_dir / "protocol.json", record)

    fixed_samples = collect(data["train"])
    models = {"ranking": ranking}
    initial = copy.deepcopy(ranking)
    initial.priority.reset_parameters()
    for mode in ("fixed", "closed_loop"):
        model = copy.deepcopy(initial)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=1e-4)
        rng = np.random.default_rng(args.seed)
        first = fixed_samples if mode == "fixed" else collect(data["train"], ranking)
        first_loss = fit(model, first, optimizer, rng, 1, mode)
        del first
        second = fixed_samples if mode == "fixed" else collect(data["train"], model)
        second_loss = fit(model, second, optimizer, rng, 2, mode)
        del second
        path = args.out_dir / f"{mode}.pt"
        torch.save({"pooling": "summary", "width": saved["width"], "state_dict": model.state_dict()}, path)
        record["training"][mode] = {"mse": [first_loss, second_loss], "checkpoint_sha256": sha256_file(path),
                                    "samples_per_round": data["train"].batch_size * len(ANCHORS),
                                    "optimizer_steps": 2 * EPOCHS * len(fixed_samples)}
        models[mode] = model
        _write_json(args.out_dir / "protocol.json", record)

    for split in SPLITS:
        _write_json(args.out_dir / f"{split}.json", evaluate(data[split], refs[split], models))
        print(f"Evaluated {split}", flush=True)


if __name__ == "__main__":
    main()

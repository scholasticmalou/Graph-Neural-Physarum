"""Probe and train the paired linear stability experiment."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median

import networkx as nx
import numpy as np
import torch

from run_neural_physarum_v2 import (
    BATCH_SIZE, SPLITS, TASK, WIDTH, _chart, _chunks, _evaluate_split, _freeze_references,
    _load_data, _read_references, _source_hashes, _train_one, _write_json,
)
from src.box_softmax import box_softmax
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file, sha256_tensors
from src.neural_physarum_v2 import BACKBONES, PHYSPROP_MODES, NeuralPhysarumV2, rollout, uniform_native_shares
from src.physical_observables import observe, prepare_topology


def displaced(x, chart, direction, radius):
    free = chart.edge_mask & (x > chart.lower + 1e-8) & (x < chart.upper - 1e-8)
    logits = torch.where(chart.edge_mask, x, 1.0).log()
    return box_softmax(logits + radius * torch.where(free, direction, 0.0), chart)


@torch.no_grad()
def probe_group(model, batch, seed):
    chart, topology = _chart(batch), prepare_topology(batch)
    x = x0 = uniform_native_shares(chart)
    hidden = None

    def update(state, memory):
        fields = observe(state, chart, batch, topology, perturb=True, encoding="bounded")
        action, updated = model(fields, topology, memory, chart, state, x0)
        return box_softmax(torch.where(chart.edge_mask, state, 1.0).log() + action, chart), updated

    for _ in range(10):
        x, hidden = update(x, hidden)
    chart.require_feasible(x, atol=1e-12)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    direction = torch.randn(x.shape, generator=generator, dtype=x.dtype).to(x.device)
    plus, minus = [displaced(x, chart, direction, radius) for radius in (0.01, -0.01)]
    chart.require_feasible(plus, atol=1e-12)
    chart.require_feasible(minus, atol=1e-12)
    initial = (plus - minus).norm(dim=1)
    hp = hm = hidden
    result = {}
    for horizon in range(1, 6):
        plus, hp = update(plus, hp)
        minus, hm = update(minus, hm)
        if horizon in (1, 3, 5):
            ratio = (plus - minus).norm(dim=1)[initial > 1e-12] / initial[initial > 1e-12]
            result[str(horizon)] = ratio.tolist()
    return result


def diagnose(data, archive, output, device):
    groups = {"selection": list(_chunks(data["selection"], BATCH_SIZE))}
    for split in SPLITS:
        for density in ("dense", "sparse"):
            groups[f"{split}_{density}"] = [row["graph"] for row in data[split] if row["density"] == density]
    rows = {}
    for seed in range(5):
        folder = archive / f"seed{seed}"
        protocol = json.loads((folder / "protocol.json").read_text())
        path = folder / "rung3" / "best.pt"
        assert sha256_file(path) == protocol["models"]["3"]["checkpoint_sha256"]
        assert protocol["splits"]["selection_sha256"] == batch_fingerprint(data["selection"])
        for split in SPLITS:
            assert protocol["splits"][split] == [batch_fingerprint(row["graph"]) for row in data[split]]
        weights = torch.load(path, weights_only=True, map_location="cpu")
        model = NeuralPhysarumV2(3, width=WIDTH, observation_encoding="bounded").to(device=device, dtype=torch.float64)
        model.load_state_dict(weights["state_dict"])
        model.eval()
        scores = {}
        for group, batches in groups.items():
            samples = [probe_group(model, batch, 9600 + i) for i, batch in enumerate(batches)]
            paired = {h: [v for sample in samples for v in sample[h]] for h in ("1", "3", "5")}
            scores[group] = {h: {"median": median(v), "ratios": v} for h, v in paired.items()}
        rows[str(seed)] = scores
        print(f"probe seed={seed} " + str({g: round(v["5"]["median"], 4) for g, v in scores.items()}), flush=True)
    dense = ("selection", *(f"{split}_dense" for split in SPLITS))
    separates = all(rows["0"][g]["5"]["median"] < min(rows[s][g]["5"]["median"] for s in ("1", "2"))
                    for g in dense)
    _write_json(output, {"rows": rows, "intervention": "perturb" if separates else "sparse"})


def sparsify(batch):
    rng = np.random.default_rng(20261209)
    lengths, edges, mask = batch.lengths.clone(), batch.edge_index.clone(), batch.edge_mask.clone()
    indices = sorted(rng.choice(batch.batch_size, 48, replace=False).tolist())
    for i in indices:
        valid = mask[i].nonzero().flatten().tolist()
        raw = edges[i, :, valid].T.tolist()
        tree = nx.utils.UnionFind()
        keep, chords = [], []
        n = int(batch.node_mask[i].sum())
        for j in rng.permutation(len(raw)):
            u, v = raw[j]
            if tree[u] != tree[v]:
                tree.union(u, v)
                keep.append(valid[j])
            else:
                chords.append(valid[j])
        if len(keep) != n - 1 or len(chords) < n // 4:
            raise ValueError("Invalid tree-plus-chord training graph")
        keep = sorted(keep + chords[:n // 4])
        lengths[i, :len(keep)] = batch.lengths[i, keep]
        lengths[i, len(keep):] = 1.0
        edges[i, :, :len(keep)] = batch.edge_index[i, :, keep]
        edges[i, :, len(keep):] = 0
        mask[i].zero_()
        mask[i, :len(keep)] = True
    if not ((batch.demands.abs().sum(dim=-1) > 0) | ~batch.node_mask).all():
        raise ValueError("Training demands must cover all live nodes")
    return replace(batch, lengths=lengths, edge_index=edges, edge_mask=mask), indices


def train(data, args, device):
    refs_path = args.references
    indices = []
    if args.mode == "sparse":
        data["train"], indices = sparsify(data["train"])
    if args.freeze:
        _freeze_references(data["train"], refs_path)
        return
    refs = _read_references(data["train"], refs_path)
    rng = torch.Generator(device="cpu").manual_seed(41600 + args.seed)

    def make_perturbation(chart):
        direction = torch.randn(chart.edge_mask.shape, generator=rng, dtype=torch.float64).to(device)
        def perturb(step, shares):
            return displaced(shares, chart, direction, 0.01) if step == 10 else shares
        return perturb

    torch.manual_seed(args.seed * 100 + 3)
    model = NeuralPhysarumV2(3, width=WIDTH, observation_encoding="bounded",
                             backbone=args.backbone, physprop_mode=args.physprop_mode).to(device=device, dtype=torch.float64)
    initial_sha = sha256_tensors(model.state_dict())
    shared_initial_sha = sha256_tensors({k: v for k, v in model.state_dict().items() if not k.startswith("layers.")})
    args.output.mkdir(parents=True, exist_ok=True)
    result = _train_one(model, data, refs, args.seed, args.output / "rung3",
                        make_perturbation=make_perturbation if args.mode == "perturb" else None)
    _write_json(args.output / "protocol.json", {
        "seed": args.seed, "task": TASK, "variant": {"stability_intervention": args.mode,
                                                    "backbone": args.backbone, "physprop_mode": args.physprop_mode},
        "initial_sha256": initial_sha, "references_sha256": sha256_file(refs_path),
        "shared_initial_sha256": shared_initial_sha,
        "training_sha256": batch_fingerprint(data["train"]), "selection_sha256": batch_fingerprint(data["selection"]),
        "source_sha256": {**_source_hashes(), Path(__file__).name: sha256_file(__file__)},
        "sparse_indices": indices, "models": {"3": result},
        "evaluations": {"3": {split: _evaluate_split(model, data[split]) for split in SPLITS}},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("probe", "base", "perturb", "sparse"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--references", type=Path)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0, choices=range(5))
    parser.add_argument("--backbone", choices=BACKBONES, default="gnn")
    parser.add_argument("--physprop-mode", choices=PHYSPROP_MODES, default="full")
    args = parser.parse_args()
    if args.backbone == "physprop" and args.mode == "probe":
        parser.error("The historical stability probe is specific to its archived GNN cohorts")
    if args.backbone == "gnn" and args.physprop_mode != "full":
        parser.error("PhysProp modes require --backbone physprop")
    torch.set_num_threads(1)
    enable_strict_determinism(args.seed)
    device = torch.device(args.device)
    data = _load_data(device)
    if args.mode == "probe":
        diagnose(data, args.archive, args.output, device)
    else:
        train(data, args, device)


if __name__ == "__main__":
    main()

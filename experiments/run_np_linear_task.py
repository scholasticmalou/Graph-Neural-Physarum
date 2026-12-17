"""Fit the selected bounded policy on an existing non-A linear suite."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit_genfp_linear import SPLIT_NAMES
import run_genfp as datasets
from run_neural_physarum_v2 import (
    SEEDS, TASK, WIDTH, _chunks, _evaluate_policy, _freeze_references,
    _read_references, _source_hashes, _train_one, _write_json,
)
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file
from src.neural_physarum_v2 import BACKBONES, PHYSPROP_MODES, NeuralPhysarumV2


@torch.no_grad()
def evaluate_splits(policy, make_batch, specs, task_name, task, archive):
    results = {}
    for split in sorted(set(specs) & set(SPLIT_NAMES)):
        frozen = archive["synthetic"][task_name][SPLIT_NAMES[split]]
        if (frozen["spec"], frozen["gamma"], frozen["lambda_fail"]) != (
                specs[split], task["gamma"], task["lambda_fail"]):
            raise ValueError(f"Historical task protocol mismatch at {task_name}/{split}")
        batch = make_batch(split)
        methods = frozen["methods"]
        refs = methods["Best_Known_Ref"]["per_graph_mean_total"]
        if len(refs) != batch.batch_size or any(not np.isfinite(ref) or ref <= 0 for ref in refs):
            raise ValueError(f"Invalid Best Known Ref at {task_name}/{split}")
        rows = [{**_evaluate_policy(policy, graph, task=task), "reference": ref}
                for graph, ref in zip(_chunks(batch, 1), refs)]
        gaps = {str(step): float(np.mean([100 * (r["checkpoints"][str(step)]["objective"] / r["reference"] - 1)
                                         for r in rows])) for step in (5, 10, 15)}
        results[split] = {"batch_sha256": batch_fingerprint(batch), "gaps": gaps, "rows": rows}
        print(f"{task_name}/{split} T15 gap: {gaps['15']:.6g}%", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = [name for name in datasets.LINEAR_TASKS if name != datasets.LINEAR_TRANSFER_TASK]
    parser.add_argument("task", choices=tasks)
    parser.add_argument("references", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=0, choices=SEEDS)
    parser.add_argument("--freeze-references", action="store_true")
    parser.add_argument("--backbone", choices=BACKBONES, default="gnn")
    parser.add_argument("--physprop-mode", choices=PHYSPROP_MODES, default="full")
    args = parser.parse_args()
    if args.backbone == "gnn" and args.physprop_mode != "full":
        parser.error("PhysProp modes require --backbone physprop")
    if not args.freeze_references and (args.out is None or args.archive is None):
        parser.error("--out and --archive are required for training")
    torch.set_num_threads(1)
    enable_strict_determinism(args.seed)
    regime, gamma, failure_weight = datasets.LINEAR_TASKS[args.task]
    task = dict(TASK, gamma=gamma, lambda_fail=failure_weight, regime=regime)
    specs = datasets._split_specs("linear", False, args.task)

    def make_batch(split):
        return datasets.generate_delaunay_dataset(**specs[split], dtype=torch.float64)

    train = make_batch("train")
    if args.freeze_references:
        _freeze_references(train, args.references, task=task)
        return
    archive = json.loads(args.archive.read_text(encoding="utf-8"))
    refs = _read_references(train, args.references, task=task)
    selection = make_batch("validation")
    torch.manual_seed(args.seed * 100 + 3)
    policy = NeuralPhysarumV2(3, width=WIDTH, observation_encoding="bounded",
                              backbone=args.backbone, physprop_mode=args.physprop_mode).double()
    model = _train_one(policy, {"train": train, "selection": selection}, refs, args.seed, args.out / "rung3",
                       task=task)
    evaluations = evaluate_splits(policy, make_batch, specs, args.task, task, archive)
    _write_json(args.out / "protocol.json", {
        "seed": args.seed, "task": task, "configs": specs, "model": model, "evaluations": evaluations,
        "backbone": args.backbone, "physprop_mode": args.physprop_mode,
        "sources": _source_hashes(), "references_sha256": sha256_file(args.references),
        "archive_sha256": sha256_file(args.archive), "train_sha256": batch_fingerprint(train),
        "selection_sha256": batch_fingerprint(selection),
    })


if __name__ == "__main__":
    main()

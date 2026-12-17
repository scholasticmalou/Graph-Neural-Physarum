"""Published DiOpt Algorithm 1 with the author diffusion module on BIOAI tasks."""

import argparse
from dataclasses import asdict, dataclass, fields
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from experiments import run_genfp as tasks
from experiments.baselines import diopt_upstream as upstream
from experiments.baselines.diopt_author import AuthorTransport, author_eval_score
from experiments.baselines.diopt_problem import (
    Capacity, MATERIAL_TOL, OutsideCapacity, PRESSURE_TOL, Score, TransportProblem, training_label,
)
from src.datasets import GraphBatch, generate_delaunay_dataset
from src.determinism import batch_fingerprint, enable_strict_determinism, model_weights_sha256, sha256_file
from src.hanoi_hydraulics import WaterNetworkBatch, generate_synthetic_water_dataset, track_gga_calls
from src.transport_feedback import HydraulicTransportFeedback, LinearTransportFeedback


SCHEMA = "diopt_transport_v1"
CHECKPOINT_SCHEMA = "diopt_transport_author_v2"
PILOT_CODE = {
    "experiments/baselines/run_diopt.py": "abb8b8ed16d3b750d2239e0abc6eacb3e8ab6dc1b56e712ce11080a1768ac15d",
    "experiments/baselines/diopt_upstream.py": "0085df46c14069be8d52e6aafd60d108a9378688e20da24bdd96fb074a4fb7ff",
}
PUBLIC_CAP = {"water": Capacity(512, 512, 4), "linear": Capacity(320, 512, 1)}
SMOKE_CAP = {"water": Capacity(64, 96, 4), "linear": Capacity(64, 192, 1)}


@dataclass(frozen=True)
class Training:
    epochs: int = 10000
    supervised_ratio: float = .2
    timesteps: int = 100
    train_samples: int = 16
    eval_samples: int = 64
    batch_size: int = 200
    learning_rate: float = .0003


def sources():
    files = ("experiments/baselines/run_diopt.py", "experiments/baselines/diopt_problem.py",
             "experiments/baselines/diopt_upstream.py", "experiments/baselines/diopt_author.py",
             "experiments/run_genfp.py", "src/baselines.py",
             "src/hanoi_hydraulics.py", "src/physics.py", "src/material_coordinates.py", "src/datasets.py")
    return {f: sha256_file(ROOT/f) for f in files}


def write_json(path, value):
    fd, name = tempfile.mkstemp(dir=path.parent)
    pending = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(value, file, indent=2, allow_nan=False)
            file.write("\n")
        # A concurrent run cannot overwrite the first complete result.
        os.link(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def load_split(domain, task, split, smoke, device, frozen_file=None):
    if domain == "water":
        adapter = HydraulicTransportFeedback()
        factory = generate_synthetic_water_dataset
    else:
        _, gamma, lam = tasks.LINEAR_TASKS[task]
        adapter = LinearTransportFeedback(gamma=gamma, lambda_fail=lam)
        factory = generate_delaunay_dataset
    spec = tasks._split_specs(domain, smoke, task)[split]
    if frozen_file is not None:
        saved = torch.load(frozen_file, map_location="cpu", weights_only=True)
        if (saved["format"], saved["domain"], saved["task"], saved["smoke"]) != ("diopt_input_tensors_v1", domain, task, smoke):
            raise ValueError("Frozen inputs have a different task or sample protocol")
        entry = saved["splits"][split]
        cls = WaterNetworkBatch if domain == "water" else GraphBatch
        graphs = [cls(**row) for row in entry["graphs"]]
        if (entry["spec"] != spec or len(graphs) != spec["num_graphs"]
                or [batch_fingerprint(g) for g in graphs] != entry["graph_sha256"]):
            raise ValueError("Frozen split parameters or tensor fingerprints differ")
        return adapter, [g.to(device) for g in graphs]
    return adapter, list(tasks._graphs(factory(**spec, dtype=torch.float64).to(device)))


def freeze_inputs(args, device):
    data = {}
    specs = tasks._split_specs(args.domain, args.smoke, args.linear_task)
    for split in ("train", "validation"):
        _, graphs = load_split(args.domain, args.linear_task, split, args.smoke, torch.device("cpu"))
        data[split] = dict(spec=specs[split], graph_sha256=[batch_fingerprint(g) for g in graphs],
                           graphs=[{f.name: getattr(g, f.name) for f in fields(g)} for g in graphs])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(dir=args.out.parent)
    try:
        with os.fdopen(fd, "wb") as file:
            torch.save(dict(format="diopt_input_tensors_v1", domain=args.domain, task=args.linear_task,
                            smoke=args.smoke, splits=data), file)
        os.link(filename, args.out)
    finally:
        Path(filename).unlink(missing_ok=True)
    print(f"Frozen train and validation inputs: {sha256_file(args.out)}", flush=True)


def actor_for(condition, capacity, config):
    # Upstream creates its Gaussian draws with the default dtype, as in its own driver.
    torch.set_default_dtype(torch.float64)
    cls = upstream.load_diffusion()
    return cls(condition.numel(), capacity.edges-1, noise_ratio=1., beta_schedule="cosine",
               n_timesteps=config.timesteps, eval_sample=config.eval_samples).to(condition.device)


@torch.no_grad()
def candidates(actor, states, count):
    condition = states.repeat_interleave(count, dim=0)
    flat = actor.sample(condition, normal=True)
    return flat.view(len(states), count, -1)


@torch.no_grad()
def evaluate(actor, items, count, seed, *, pilot_v1=False):
    device = next(actor.parameters()).device
    rows = []
    # Replaying validation must not consume the training generator state.
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        for key, p in items:
            start = time.perf_counter()
            with track_gga_calls() as stats:
                actions = candidates(actor, p.condition.unsqueeze(0), count)[0]
                designs = p.decode(actions)
                calls = p.physical_calls
                scores = [p.score(x) for x in designs]
                if pilot_v1:
                    winner = min(range(count), key=lambda i: scores[i].rank())
                else:
                    winner = max(range(count), key=lambda i: author_eval_score(scores[i]))
                design, score = designs[winner], scores[winner]
                full = p.lo.new_zeros(p.graph.edge_mask.shape)
                full[0, p.edge_indices] = design
                native = p.chart.to_native(full)[0, p.edge_indices].tolist()
                row = dict(instance=key, graph_sha256=p.graph_sha256, size=[p.n, p.m, p.k], task=asdict(p.adapter),
                           selected_index=winner, selected=asdict(score), native_design=native,
                           shares=design.tolist(), candidates=count, denoising_steps=actor.n_timesteps,
                           physical_calls=p.physical_calls-calls, seconds=time.perf_counter()-start, gga=stats.to_dict(),
                           candidate_scores=[asdict(s) for s in scores])
                rows.append(row)
    return rows


def validation_key(rows):
    s = [r["selected"] for r in rows]
    return (sum(x["failure"] is not None for x in s), sum(not x["feasible"] for x in s),
            sum(x["objective"] for x in s if x["objective"] is not None))


def checkpoint_schema(saved):
    expected = sources()
    schema = saved["schema"]
    if schema == SCHEMA:
        expected.pop("experiments/baselines/diopt_author.py")
        expected.update(PILOT_CODE)
    if (schema not in (SCHEMA, CHECKPOINT_SCHEMA) or saved["upstream"] != upstream.REVISION
            or saved["source_sha256"] != expected):
        raise ValueError("Checkpoint source or schema mismatch")
    return schema


def make_labels(args, device):
    maxiter = args.label_iterations if args.label_iterations is not None else (70 if args.smoke else 150)
    if maxiter < 1:
        raise ValueError("Expected a positive label solver iteration budget")
    adapter, graphs = load_split(args.domain, args.linear_task, "train", args.smoke, device, args.split_data)
    rows = []
    for i, g in enumerate(graphs):
        p = TransportProblem(g, adapter, args.capacity)
        with track_gga_calls() as stats:
            x, score, info = training_label(p, maxiter)
        rows.append(dict(graph_sha256=p.graph_sha256, shares=x.tolist(), score=asdict(score),
                         cost={**info, "gga": stats.to_dict()}))
        print(f"label {i+1}/{len(graphs)} feasible={score.feasible} calls={info['physical_calls']}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, dict(schema=SCHEMA, domain=args.domain, linear_task=args.linear_task, split="train",
                              smoke=args.smoke, solver="SLSQP", maxiter=maxiter, rows=rows, source_sha256=sources()))


def read_labels(path, domain, task, smoke, problems):
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data["schema"], data["domain"], data["linear_task"], data["smoke"], data["split"]) != (
            SCHEMA, domain, task, smoke, "train"):
        raise ValueError("Label split or task disagrees with training configuration")
    rows = {r["graph_sha256"]: r for r in data["rows"]}
    if len(rows) != len(data["rows"]) or set(rows) != {p.graph_sha256 for p in problems}:
        raise ValueError("Training label instance fingerprints disagree")
    actions, references, bank = {}, {}, {}
    for p in problems:
        key = p.graph_sha256
        x = p.lo.new_tensor(rows[key]["shares"])
        if (x.shape != p.lo.shape or (x < p.lo-MATERIAL_TOL).any() or (x > p.hi+MATERIAL_TOL).any()
                or abs(float(x.sum())-1) > MATERIAL_TOL):
            raise ValueError("Label violates the material constraints")
        score = p.score(x)
        if score.failure or not math.isclose(score.objective, rows[key]["score"]["objective"], rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError("Label objective failed independent rescoring")
        action = p.encode(x)
        if score.feasible:
            actions[key] = action
        references[key], bank[key] = score.objective, (action, score)
    if not actions:
        raise ValueError("No feasible supervised training labels. Inspect solver status and label budget.")
    return actions, references, bank


def train(args, device):
    config = Training(epochs=5, timesteps=5, train_samples=3, eval_samples=4, batch_size=2) if args.smoke else Training()
    cfg = asdict(config)
    for key in ("epochs", "timesteps", "train_samples", "eval_samples", "batch_size"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    config = Training(**cfg)
    if min(config.epochs, config.timesteps, config.train_samples, config.eval_samples, config.batch_size) < 1 or config.epochs < 3:
        raise ValueError("Need positive budgets and at least three epochs for the two training stages")
    args.out.mkdir(parents=True, exist_ok=False)
    a, graphs = load_split(args.domain, args.linear_task, "train", args.smoke, device, args.split_data)
    p_train = [TransportProblem(g, a, args.capacity) for g in graphs]
    a, val = load_split(args.domain, args.linear_task, "validation", args.smoke, device, args.split_data)
    val_items = [(i, TransportProblem(g, a, args.capacity)) for i, g in enumerate(val)]
    with track_gga_calls() as stats:
        actions, _, bank = read_labels(args.labels, args.domain, args.linear_task, args.smoke, p_train)
    training = AuthorTransport(p_train, bank, config, device)
    actor = training.trainer.actor
    metadata = dict(schema=CHECKPOINT_SCHEMA, upstream=upstream.REVISION, domain=args.domain, linear_task=args.linear_task,
                    capacity=asdict(args.capacity), condition_dim=p_train[0].condition.numel(), seed=args.seed,
                    smoke=args.smoke, config=cfg, source_sha256=sources(), label_sha256=sha256_file(args.labels),
                    input_bundle_sha256=sha256_file(args.split_data) if args.split_data else None,
                    train_inputs=[p.graph_sha256 for p in p_train], validation_inputs=[p.graph_sha256 for _,p in val_items],
                    supervised_feasible_labels=len(actions), label_verification_gga=stats.to_dict(),
                    pressure_tol_m=PRESSURE_TOL, material_tol=MATERIAL_TOL,
                    run_profile="paper_budget" if not args.smoke and config == Training() else "reduced_or_custom_budget",
                    model_for_evaluation="final_epoch", batch_size_source="author method_default_args; overrides recorded in config",
                    bootstrap_source="DiffOpt.train / Diffusion.sample_n / QAdv / method_new.Buffer",
                    supervised_epochs=max(1, math.floor(config.supervised_ratio*config.epochs)))
    write_json(args.out/"protocol.json", metadata)
    warm = metadata["supervised_epochs"]
    warm_ids = [i for i,p in enumerate(p_train) if p.graph_sha256 in actions]
    for epoch in range(config.epochs):
        is_warm = epoch < warm
        pool = warm_ids if is_warm else list(range(len(p_train)))
        phase = "supervised" if is_warm else "bootstrap"
        losses, before = [], training.calls
        actor.train()
        start = time.perf_counter()
        with track_gga_calls() as stats:
            order = torch.randperm(len(pool)).tolist()
            for offset in range(0, len(pool), config.batch_size):
                idx = torch.tensor([pool[i] for i in order[offset:offset+config.batch_size]], device=device)
                loss = training.supervised_step(idx) if is_warm else training.bootstrap_step(idx)
                if not math.isfinite(loss):
                    raise FloatingPointError("Nonfinite DiOpt loss")
                losses.append(loss)
            train_gga = stats.to_dict()
        actor.eval()
        log = dict(epoch=epoch+1, phase=phase, loss=sum(losses)/len(losses), physical_calls=training.calls-before,
                   seconds=time.perf_counter()-start, gga=train_gga)
        if epoch+1 in (warm, config.epochs) or (args.validate_every and (epoch+1) % args.validate_every == 0):
            valid = evaluate(actor, val_items, config.eval_samples, args.seed+9000)
            log["validation"] = dict(key=validation_key(valid), candidates=config.eval_samples*len(val_items))
            if epoch+1 in (warm, config.epochs):
                snapshot = "policy" if epoch+1 == config.epochs else "supervised"
                ckpt = dict(**metadata, epoch=epoch+1, weights=actor.state_dict(), weight_sha256=model_weights_sha256(actor))
                tmp = args.out/f"{snapshot}.tmp"
                torch.save(ckpt, tmp)
                tmp.replace(args.out/f"{snapshot}.pt")
                write_json(args.out/f"{snapshot}-validation.json", valid)
                log["snapshot"] = snapshot
        with (args.out/"history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(log, allow_nan=False)+"\n")
        if "validation" in log or args.smoke:
            print(f"epoch {epoch+1} {phase} loss={log['loss']:.5g} validation={log.get('validation')}", flush=True)


def eval_checkpoint(args, device):
    ckpt = torch.load(args.checkpoint, weights_only=True, map_location=device)
    schema = checkpoint_schema(ckpt)
    capacity, config = Capacity(**ckpt["capacity"]), Training(**ckpt["config"])
    domain, task, smoke = ckpt["domain"], ckpt["linear_task"], ckpt["smoke"]
    if args.split in tasks.CASES:
        if args.split_data is not None:
            raise ValueError("The frozen train/validation bundle is for synthetic splits")
        if (domain == "water") != (args.split == "water-real") or (domain == "linear" and task != tasks.LINEAR_TRANSFER_TASK):
            raise ValueError("Real transfer requires weights trained on the matching task")
        adapter = HydraulicTransportFeedback() if domain == "water" else LinearTransportFeedback()
        names = args.case or tasks.CASES[args.split]
        if any(n not in tasks.CASES[args.split] for n in names):
            raise ValueError("Unknown real network")
        records = [(n, *tasks._real_case(args.split, n, adapter, device)) for n in names]
    else:
        if args.case or args.split not in tasks._split_specs(domain, smoke, task) or args.split == "train":
            raise ValueError("Invalid evaluation split for checkpoint")
        a, gs = load_split(domain, task, args.split, smoke, device, args.split_data)
        if args.split == "validation" and [batch_fingerprint(g) for g in gs] != ckpt["validation_inputs"]:
            raise ValueError("Validation inputs differ from the checkpoint. Supply its frozen split data.")
        records = [(i, g, a) for i, g in enumerate(gs)]
    supported, omitted = [], []
    for n, g, a in records:
        try:
            supported.append((n, TransportProblem(g, a, capacity)))
        except OutsideCapacity as exc:
            omitted.append(dict(instance=n, graph_sha256=batch_fingerprint(g), reason=str(exc)))
    rows = []
    if supported:
        actor = actor_for(supported[0][1].condition, capacity, config)
        actor.load_state_dict(ckpt["weights"], strict=True)
        if model_weights_sha256(actor) != ckpt["weight_sha256"]:
            raise ValueError("Checkpoint weights mismatch")
        actor.eval()
        rows = evaluate(actor, supported, config.eval_samples, ckpt["seed"]+9000, pilot_v1=(schema == SCHEMA))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, dict(schema=schema, epoch=ckpt["epoch"], domain=domain, linear_task=task, split=args.split, smoke=smoke,
                              seed=ckpt["seed"], upstream=upstream.REVISION, config=ckpt["config"],
                              checkpoint_sha256=sha256_file(args.checkpoint), capacity=ckpt["capacity"],
                              weight_sha256=ckpt["weight_sha256"], instances=len(records), outside_capacity=omitted,
                              evaluated=len(rows), service_feasible=sum(r["selected"]["feasible"] for r in rows),
                              all_candidates_failed=sum(r["selected"]["failure"] is not None for r in rows), rows=rows))
    print(f"{args.split} evaluated={len(rows)}/{len(records)}, feasible={sum(r['selected']['feasible'] for r in rows)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch")
    for name in ("freeze-inputs", "labels", "train", "eval"):
        s = sub.add_parser(name)
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
        s.add_argument("--threads", type=int, default=1)
        if name != "freeze-inputs":
            s.add_argument("--split-data", type=Path, help="Verified frozen train/validation graph tensors")
        if name != "eval":
            s.add_argument("--domain", required=True, choices=("water", "linear"))
            s.add_argument("--linear-task", default=tasks.LINEAR_TRANSFER_TASK, choices=tasks.LINEAR_TASKS)
            s.add_argument("--capacity", nargs=3, type=int, metavar=("N","M","K"))
            s.add_argument("--smoke", action="store_true")
        if name == "labels":
            s.add_argument("--label-iterations", type=int)
        if name == "train":
            s.add_argument("--labels", type=Path, required=True)
            s.add_argument("--seed", type=int, default=0)
            s.add_argument("--validate-every", type=int, default=0, help="Additional read-only validation interval")
            for field in ("epochs", "timesteps", "train-samples", "eval-samples", "batch-size"):
                s.add_argument("--"+field, type=int)
        if name == "eval":
            s.add_argument("--checkpoint", type=Path, required=True)
            s.add_argument("--split", required=True, choices=("validation","id","ood42","ood50","ood100",*tasks.CASES))
            s.add_argument("--case", action="append")
    args = parser.parse_args(argv)
    if args.command == "fetch":
        upstream.fetch()
        print(f"Verified DiOpt {upstream.REVISION} in {upstream.CACHE}")
        return
    if args.threads < 1 or getattr(args, "validate_every", 0) < 0:
        parser.error("Expected positive thread count and nonnegative validation interval")
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    if args.command != "eval":
        if args.domain == "water" and args.linear_task != tasks.LINEAR_TRANSFER_TASK:
            parser.error("--linear-task applies to linear experiments")
        defaults = SMOKE_CAP if args.smoke else PUBLIC_CAP
        args.capacity = Capacity(*args.capacity) if args.capacity else defaults[args.domain]
    torch.set_num_threads(args.threads)
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
    enable_strict_determinism(getattr(args,"seed",0))
    {"freeze-inputs": freeze_inputs, "labels": make_labels, "train": train, "eval": eval_checkpoint}[
        args.command](args, torch.device(args.device))


if __name__ == "__main__":
    main()

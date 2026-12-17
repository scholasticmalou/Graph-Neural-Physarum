"""Single-variable continuations of the archived task-conditioned mean policy."""

import argparse
from pathlib import Path
from statistics import fmean
import time

import numpy as np
import torch

from benchmark_np_water_anchors import ANCHORS, anchor_loss
from run_neural_physarum_v2 import BATCH_SIZE, GRAD_CLIP, LEARNING_RATE, WEIGHT_DECAY, _chunks, _write_json
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file, sha256_tensors
from src.genfp_water_feedback import FeedbackMean
from src.hanoi_hydraulics import WaterNetworkBatch, track_gga_calls
from src.transport_feedback import HydraulicTransportFeedback
from summarize_np_water_causal import read
from train_genfp_receiver_gnn import FIELDS, SEEDS, STEPS, TASKS, TaskPair, assess, make_data, reference, score_rows
from train_np_water_anchors import SERVICE_TOL_M
from water_coverage_panel import coverage_panel


ARMS = ("A", "W", "F", "C")
EPOCHS = 6
COLD_EPOCHS = 4
TRAIN_DONOR_SEED = 6011
STRESS_SEED = 7112


def write_panels(path):
    torch.set_num_threads(1)
    enable_strict_determinism(0)
    g, r = coverage_panel(16, TRAIN_DONOR_SEED, "cpu")
    held, v = coverage_panel(12, STRESS_SEED, "cpu")
    torch.save({"train": vars(g), "stress": vars(held), "diagnostics": {"train": r, "stress": v},
                "digests": {"train": batch_fingerprint(g), "stress": batch_fingerprint(held)}}, path)
    print(r, v, flush=True)


def read_panels(path, device):
    panels = torch.load(path, map_location="cpu", weights_only=True)
    graphs = {k: WaterNetworkBatch(**panels[k]).to(device) for k in ("train", "stress")}
    if {k: batch_fingerprint(v) for k, v in graphs.items()} != panels["digests"]:
        raise ValueError("Frozen coverage panel hash mismatch")
    return graphs, panels["diagnostics"]


def warm_start(args, device):
    folder = args.archive / f"mean{args.seed}"
    record = read(folder / "run.json")
    checkpoint = folder / "best.pt"
    digest = sha256_file(checkpoint)
    if record["mode"] != "mean" or record["seed"] != args.seed or digest != record["checkpoint_sha256"]:
        raise ValueError("Unexpected archived mean checkpoint")
    model = FeedbackMean(progress=args.arm == "F", blind=args.arm == "W").to(device=device, dtype=torch.float64)
    missing, unexpected = model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True), strict=False)
    if missing != ["progress_context.weight"] or unexpected or torch.count_nonzero(model.progress_context.weight):
        raise ValueError("Warm restart must reproduce archived parameters plus a zero projection")
    return model, digest, record["data_sha256"]


def slots(rng):
    groups = [rng.permutation(np.arange(lo, hi)).reshape(-1, BATCH_SIZE) for lo, hi in ((0, 48), (48, 64))]
    blocks = np.concatenate(groups)
    return blocks[rng.permutation(len(blocks))].tolist()


@torch.no_grad()
def delivery(model, graph, adapter):
    result, counts = [], []
    for g in _chunks(graph, BATCH_SIZE):
        pair = TaskPair(g, adapter)
        with track_gga_calls() as calls:
            trace = pair.trajectory(model)
        if (calls.nominal_calls, calls.n1_calls, calls.other_calls) != (STEPS, 0, 0):
            raise ValueError("Unexpected solves inside adaptation")
        counts.append(calls.to_dict())
        path = [score_rows(pair.score(x, FIELDS), g) for x in trace.shares]
        for i, terminal in enumerate(path[-1]):
            history = [rows[i] for rows in path]
            service = [j for j, v in enumerate(history) if v["nom_max_deficit"] <= SERVICE_TOL_M]
            best = min(service, key=lambda j: history[j]["total"]) if service else None
            result.append({**terminal, "first_service": service[0] if service else None, "best_service": best,
                           "path": [{k: r[k] for k in FIELDS} for r in history]})
    return {"rows": result, "adapt_gga": counts}


def train(args):
    if None in (args.arm, args.seed, args.archive, args.out):
        raise ValueError("Training requires an arm, seed, archive and output")
    start = time.perf_counter()
    torch.set_num_threads(1)
    enable_strict_determinism(args.seed * 100 + 3)
    device = torch.device(args.device)
    panel, _ = read_panels(args.panels, device)
    data = make_data(device)
    model, warm_hash, old_data = warm_start(args, device)
    if args.cold:
        torch.manual_seed(args.seed * 100 + 3)
        model = FeedbackMean(progress=args.arm == "F", blind=args.arm == "W").to(device=device, dtype=torch.float64)
        warm_hash = None
    epochs = COLD_EPOCHS if args.cold else EPOCHS
    original_hash = {k: batch_fingerprint(v) for k, v in data.items()}
    if original_hash != old_data:
        raise ValueError("Original train/validation/test identities changed on continuation")
    initial = sha256_tensors(model.state_dict())
    adapter = HydraulicTransportFeedback()
    base, val = data["train"], data["validation"]
    donor = panel["train"] if args.arm == "C" else base.slice(slice(48, 64))
    ref_base = reference(base.slice(slice(0, 48)), adapter)
    ref_donor = reference(donor, adapter)
    val_ref = reference(val, adapter)
    val_batches = [TaskPair(g, adapter) for g in _chunks(val, BATCH_SIZE)]
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    rng = np.random.default_rng(781 + args.seed)
    history, batch_slots = [], []
    best, best_epoch = None, None
    args.out.mkdir(parents=True, exist_ok=False)
    for epoch in range(epochs + 1):
        tick = time.perf_counter()
        losses = []
        if epoch:
            schedule = slots(rng)
            batch_slots.append(schedule)
            model.train()
            for block in schedule:
                extra = block[0] >= 48
                idx = torch.tensor(block, device=device) - (48 if extra else 0)
                pool, refs = (donor, ref_donor) if extra else (base, ref_base)
                pair = TaskPair(pool.slice(idx), adapter)
                opt.zero_grad(set_to_none=True)
                trace = pair.trajectory(model)
                objective = torch.stack([pair.score(trace.shares[t])["total"] for t in ANCHORS])
                loss = anchor_loss(objective / refs[:, idx].flatten())
                if not loss.isfinite():
                    raise FloatingPointError("Nonfinite continuation loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP, error_if_nonfinite=True)
                opt.step()
                losses.append(loss.item())
        model.eval()
        v = assess(model, val_batches, val_ref)
        key = (-sum(v["service"]), fmean(v["mean_log_ratio"]))
        if best is None or key < best:
            best, best_epoch = key, epoch
            torch.save(model.state_dict(), args.out / "best.pt")
        stats = {"epoch": epoch, "service": v["service"], "log_ratio": v["mean_log_ratio"],
                 "train_loss": fmean(losses) if losses else None, "seconds": time.perf_counter()-tick}
        history.append(stats)
        _write_json(args.out / "history.json", history)
        print(f"{args.arm}{args.seed} epoch={epoch}/{epochs} service={v['service']} best={best_epoch} "
              f"seconds={stats['seconds']:.1f}", flush=True)
    checkpoint = args.out / "best.pt"
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True), strict=True)
    targets = {"id": data["id"], "ood42": data["ood42"], "stress": panel["stress"]}
    evals = {k: delivery(model, g, adapter) for k, g in targets.items()}
    _write_json(args.out / "run.json", {"arm": args.arm, "seed": args.seed, "warm_sha256": warm_hash,
                "cold": args.cold, "epochs": epochs,
                "initial_sha256": initial, "checkpoint_sha256": sha256_file(checkpoint), "best_epoch": best_epoch,
                "parameter_count": sum(p.numel() for p in model.parameters()), "feedback_norm": model.progress_context.weight.norm().item(),
                "original_sha256": original_hash, "panel_sha256": sha256_file(args.panels),
                "donor_slots_sha256": batch_fingerprint(donor), "batch_slots": batch_slots, "history": history,
                "tasks": TASKS, "evaluations": evals, "seconds": time.perf_counter()-start})
    print(f"finished {args.arm}{args.seed}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panels", type=Path, required=True)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--archive", type=Path)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--out", type=Path)
    p.add_argument("--cold", action="store_true")
    args = p.parse_args()
    if args.prepare:
        write_panels(args.panels)
    else:
        train(args)

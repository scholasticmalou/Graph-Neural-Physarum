"""Long nominal E/D/D_match runs on the frozen head-contrast panels."""

import argparse
from pathlib import Path
from statistics import fmean
import time

import numpy as np
import torch

from benchmark_np_water_anchors import ANCHORS, anchor_loss
from run_neural_physarum_v2 import BATCH_SIZE, GRAD_CLIP, LEARNING_RATE, WEIGHT_DECAY, _chunks, _write_json
from src.determinism import enable_strict_determinism, sha256_file, sha256_tensors
from src.genfp_boundary_head import BoundaryMean
from train_genfp_boundary_heads import SEEDS, WaterCase, assess, initial_reference, load_panels, train_batch, validation


ARMS = ("E", "D", "D_match")
EPOCHS = 24
FIRST_SELECTION_EPOCH = 20
MATCHED_UPDATE_EPOCH = 12
PANEL_HASH = "3492286d04a29002907a4255dec569db113f56672d96de85329ffc83de0b1813"


def updates(eq, alt, ids, epoch, arm):
    if arm == "D_match":
        return ((eq.slice(ids), torch.zeros_like(ids, dtype=torch.bool)),
                (alt.slice(ids), torch.ones_like(ids, dtype=torch.bool)))
    if arm in ("E", "D"):
        return (train_batch(eq, alt, ids, epoch, arm),)
    raise ValueError(f"Unknown exposure arm: {arm}")


def expected_counts(arm):
    return {"E": (64, 0, 8, 8), "D": (32, 32, 0, 8), "D_match": (64, 64, 8, 16)}[arm]


def val_key(record):
    return (-sum(record["service"]), fmean(record["log_ratio"]))


def checkpoints(args, model, *, late_epoch, data, witnesses, device):
    views = {"end": EPOCHS, "late_best": late_epoch}
    if args.arm == "D_match":
        views["update_matched"] = MATCHED_UPDATE_EPOCH
    result = {}
    for epoch in sorted(set(views.values())):
        path = args.out / (f"e{epoch}.pt" if epoch in (EPOCHS, MATCHED_UPDATE_EPOCH) else "late_best.pt")
        model.load_state_dict(torch.load(path, weights_only=True, map_location=device), strict=True)
        model.eval()
        if torch.count_nonzero(model.head_projection.weight):
            raise ValueError("Closed boundary feature learned a nonzero projection")
        result[str(epoch)] = {"file": path.name, "sha256": sha256_file(path),
                              "evals": {k: assess(model, *data[k], witnesses[k]) for k in ("id", "ood")}}
        print(f"{args.arm}{args.seed} assessed epoch {epoch}", flush=True)
    return views, result


def train(args, *, model_factory=None, training_pair=None):
    started = time.perf_counter()
    torch.set_num_threads(1)
    enable_strict_determinism(3 + args.seed * 100)
    if sha256_file(args.panels) != PANEL_HASH:
        raise ValueError("Use the byte-identical boundary pair panel from the preceding experiment")
    device = torch.device(args.device)
    data, witnesses, _, _ = load_panels(args.panels, device)
    if training_pair is not None:
        if args.arm != "D_match" or len(training_pair) != 2:
            raise ValueError("Paired training substitution requires the full D_match schedule")
        data["train"] = tuple(g.to(device) for g in training_pair)
    model = (BoundaryMean(metadata=False) if model_factory is None else model_factory()).to(
        device=device, dtype=torch.float64)
    initial = sha256_tensors(model.state_dict())
    refs = {k: torch.stack([initial_reference(g) for g in data[k]]) for k in ("train", "validation")}
    selection = [[WaterCase(b) for b in _chunks(g, BATCH_SIZE)] for g in data["validation"]]
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    rng = np.random.default_rng(7121 + args.seed)
    best, late_epoch, history, order_log = None, None, [], []
    args.out.mkdir(parents=True, exist_ok=False)
    for epoch in range(EPOCHS + 1):
        tick = time.perf_counter()
        losses = []
        eq_seen = alt_seen = pure_eq = n_updates = 0
        if epoch:
            model.train()
            order = rng.permutation(data["train"][0].batch_size)
            order_log.append(order.tolist())
            for start in range(0, len(order), BATCH_SIZE):
                ids = torch.tensor(order[start:start+BATCH_SIZE], device=device)
                for graph, condition in updates(*data["train"], ids, epoch, args.arm):
                    n_alt = condition.sum().item()
                    alt_seen += n_alt
                    eq_seen += graph.batch_size - n_alt
                    pure_eq += n_alt == 0
                    n_updates += 1
                    case = WaterCase(graph)
                    optimizer.zero_grad(set_to_none=True)
                    x = case.trace(model).shares
                    values = torch.stack([case.score(x[t])["total"] for t in ANCHORS])
                    loss = anchor_loss(values / refs["train"][condition.long(), ids])
                    if not loss.isfinite():
                        raise FloatingPointError("Nonfinite exposure-study loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP, error_if_nonfinite=True)
                    optimizer.step()
                    losses.append(loss.item())
            # A mixed D batch can be accidentally pure; record the actual count without
            # treating accidental batches as a budget-matched allocation of pure updates.
            expected = expected_counts(args.arm)
            if ((eq_seen, alt_seen, n_updates) != (expected[0], expected[1], expected[3])
                    or (args.arm != "D" and pure_eq != expected[2])):
                raise ValueError("Exposure or independent update count differs from the protocol")
        model.eval()
        service, costs = validation(model, selection, refs["validation"])
        stats = {"epoch": epoch, "service": service, "log_ratio": costs,
                 "exposure": [eq_seen, alt_seen], "pure_eq_updates": pure_eq, "updates": n_updates,
                 "train_loss": fmean(losses) if losses else None, "seconds": time.perf_counter()-tick}
        if epoch >= FIRST_SELECTION_EPOCH and (best is None or val_key(stats) < best):
            best, late_epoch = val_key(stats), epoch
            torch.save(model.state_dict(), args.out / "late_best.pt")
        if epoch == EPOCHS or (args.arm == "D_match" and epoch == MATCHED_UPDATE_EPOCH):
            torch.save(model.state_dict(), args.out / f"e{epoch}.pt")
        history.append(stats)
        _write_json(args.out / "history.json", history)
        print(f"{args.arm}{args.seed} epoch={epoch}/{EPOCHS} eq/alt={eq_seen}/{alt_seen} val={service} "
              f"late={late_epoch} seconds={stats['seconds']:.1f}", flush=True)
    views, frozen = checkpoints(args, model, late_epoch=late_epoch, data=data, witnesses=witnesses, device=device)
    _write_json(args.out / "run.json", {"arm": args.arm, "seed": args.seed, "initial_sha256": initial,
                "panel_sha256": PANEL_HASH, "history": history, "order": order_log,
                "impl_sha256": sha256_file(Path(__file__)), "device": args.device,
                "params": sum(p.numel() for p in model.parameters()), "seconds": time.perf_counter()-started,
                "views": views, "checkpoints": frozen})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", choices=SEEDS, type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    train(parser.parse_args())

"""Train only the fault readout over a fingerprinted nominal PhysProp policy."""

import argparse
from dataclasses import asdict, replace
import math
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from torch import nn
from torch.func import functional_call

from benchmark_np_water_anchors import ANCHORS, anchor_loss, water_score
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file, sha256_tensors
from src.neural_physarum_v2 import NeuralPhysarumV2, PhysPropLayer, rollout
from src.transport_feedback import HydraulicTransportFeedback
from summarize_fault_readout_comparison import ARMS, REF_ROOT, SEEDS, read, restore
from summarize_np_water_causal import SPLITS, VIEWS, contrast, delivery, late_counts, paired, read_arm, validate_evaluations
from train_np_water_anchors import (
    BATCH_SIZE, GRAD_CLIP, LEARNING_RATE, SCORE_KEYS, SERVICE_TOL_M, WEIGHT_DECAY,
    _chunks, _write_json, datasets, evaluate, selection_metrics,
)

EPOCHS = 35
CONCAT_WEIGHT = "layers.1.edge_update.0.weight"
ACTION_WEIGHT = "fault_action_gain.weight"


class FrozenReadout(nn.Module):
    def __init__(self, nominal, arm):
        super().__init__()
        if (arm not in ARMS or nominal.backbone != "physprop" or nominal.rung != 3
                or nominal.physprop_mode != "full" or nominal.physprop_signal != "nominal"
                or nominal.fault_readout != "replace" or nominal.pressure != "tangent"
                or nominal.observation_encoding != "bounded" or nominal.hydraulic_fault_ratio is not None):
            raise ValueError("Expected a nominal tangent PhysProp base and one matched fault readout")
        state = nominal.state_dict()
        width = nominal.readout.in_features
        self.options = dict(width=width, backbone="physprop", physprop_mode="full", pressure="tangent",
                            observation_encoding="bounded", emergency_offset=nominal.emergency_offset,
                            hydraulic_fault_ratio=None, physprop_signal="fault_delta", fault_readout=arm)
        self.backbone, self.physprop_mode = "physprop", "full"
        self.physprop_signal, self.uses_perturbation = "fault_delta", True
        self.observation_encoding, self.pressure = "bounded", "tangent"
        self.emergency_offset = nominal.emergency_offset
        self.policy = NeuralPhysarumV2(3, **self.options).to(nominal.readout.weight)
        n = PhysPropLayer.groups * PhysPropLayer.cd
        self.key = CONCAT_WEIGHT if arm == "concat" else ACTION_WEIGHT
        self.prefix = arm == "concat"
        self.extra = nn.Parameter(nominal.readout.weight.new_zeros((width, n) if self.prefix else (n, width)))
        state = dict(state)
        state[self.key] = self.combined_weight(state.get(self.key)).detach()
        self.policy.load_state_dict(state, strict=True)
        self.policy.requires_grad_(False)
        self.base_sha = sha256_tensors(nominal.state_dict())
        self.muted = False
        self.require_frozen()

    def combined_weight(self, base):
        return torch.cat((base, self.extra), dim=-1) if self.prefix else self.extra

    def weight(self):
        base = self.policy.layers[1].edge_update[0].weight[:, :-self.extra.size(-1)] if self.prefix else None
        return self.combined_weight(base)

    def require_frozen(self):
        if sha256_tensors(self.policy.base_policy_state_dict()) != self.base_sha:
            raise ValueError("Frozen base tensors changed")
        if {name for name, p in self.named_parameters() if p.requires_grad} != self.trainable_names():
            raise ValueError("Unexpected trainable tensors in the frozen policy")

    def trainable_names(self):
        return {"extra"}

    def checkpoint_metadata(self):
        return {}

    def load_export(self, checkpoint):
        self.policy.load_state_dict(checkpoint["state_dict"], strict=True)
        weight = checkpoint["state_dict"][self.key]
        with torch.no_grad():
            self.extra.copy_(weight[:, -self.extra.size(-1):] if self.prefix else weight)
        self.require_frozen()

    def check_gradients(self):
        return None

    def counterfactual(self, mode):
        self.muted = mode == "muted"

    def modes(self):
        return ("active", "muted")

    def export(self):
        self.require_frozen()
        return {**self.policy.state_dict(), self.key: self.weight().detach().clone()}

    def forward(self, observation, *args):
        if self.muted:
            observation = replace(observation, fault_covariance=torch.zeros_like(observation.fault_covariance))
        return functional_call(self.policy, {self.key: self.weight()}, (observation, *args))


def require_same_scores(live, archive, *, full):
    if [r["inputs_sha256"] for r in live] != [r["inputs_sha256"] for r in archive]:
        raise ValueError("Nominal and counterfactual use different graph order or inputs")
    error = 0.
    for a, b in zip(live, archive, strict=True):
        scores_a = a["path"] if full else [a["anchors"]["15"]]
        scores_b = b["path"] if full else [b["anchors"]["15"]]
        for p, q in zip(scores_a, scores_b, strict=True):
            if (p["nom_max_deficit"] <= SERVICE_TOL_M) != (q["nom_max_deficit"] <= SERVICE_TOL_M):
                raise ValueError("Muted and nominal pressure service differ")
            for key in SCORE_KEYS:
                delta = abs(p[key] - q[key]) / max(1., abs(q[key]))
                if not math.isfinite(delta) or delta > 1e-9:
                    raise ValueError(f"Expected original nominal policy: {key} relative-scale error {delta}")
                error = max(error, delta)
        if (a["best_service"] is None) != (b["best_service"] is None):
            raise ValueError("Muted and nominal BEST_SERVICE feasibility differ")
        if full and a["best_service"] is not None:
            for key in SCORE_KEYS:
                if not math.isclose(a["best_service"][key], b["best_service"][key], rel_tol=1e-9, abs_tol=1e-9):
                    raise ValueError(f"Muted and nominal BEST_SERVICE differ: {key}")
    return error


def train(args, *, model_factory=FrozenReadout):
    device = torch.device(args.device)
    det = enable_strict_determinism(args.seed)
    adapter = HydraulicTransportFeedback()
    refs_path = args.references / "train_refs.json"
    selection_path = args.references / "selection_refs.json"
    specs = datasets._split_specs("water", False)

    def batch(split):
        return datasets.generate_synthetic_water_dataset(**specs[split], dtype=torch.float64).to(device)

    original = read_arm(args.base, "water", args.seed, EPOCHS)
    ref_ckpt = args.base / f"water{args.seed}" / f"best_e{EPOCHS}.pt"
    base = restore(ref_ckpt, original, device)
    model = model_factory(base, args.arm)
    if model.extra.numel() != 384:
        raise ValueError("Expected exactly 384 independent readout parameters")
    fit, validation = batch("train"), batch("validation")
    refs, selection = read(refs_path), read(selection_path)
    values = torch.tensor([r["value"] for r in refs["rows"]], device=device, dtype=torch.float64)
    unit_rows = selection["unit_rows"]
    provenance = {"train_sha256": batch_fingerprint(fit), "selection_sha256": batch_fingerprint(validation),
                  "refs_sha256": sha256_file(refs_path), "selection_refs_sha256": sha256_file(selection_path)}
    if (any(original[k] != v for k, v in provenance.items())
            or selection["selection_split_sha256"] != provenance["selection_sha256"]
            or original["adapter"] != asdict(adapter) or refs["adapter"] != asdict(adapter)
            or [r["inputs_sha256"] for r in refs["rows"]] != [batch_fingerprint(g) for g in _chunks(fit, 1)]
            or original["service_tolerance_m"] != SERVICE_TOL_M or original["anchors"] != list(ANCHORS)
            or not bool(((values > 0) & torch.isfinite(values)).all())):
        raise ValueError("Fit or validation differs from the frozen nominal protocol")
    nominal_val = evaluate(base, adapter, validation, full=False)
    base_rank = selection_metrics(nominal_val, unit_rows)
    saved_val = original["run"][original["best_epoch"]]
    if base_rank[0] != saved_val["service_t15"] or not math.isclose(
            base_rank[1], saved_val["mean_log_ratio_t15"], rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("Restored nominal validation does not reproduce the archived checkpoint")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    rng = np.random.default_rng(args.seed)
    best, history, updates = None, [], 0
    args.out.mkdir(parents=True, exist_ok=False)
    checkpoint = args.out / "best.pt"
    for epoch in range(EPOCHS + 1):
        losses, grad_norms, gate_norms = [], [], []
        if epoch:
            model.train()
            order = rng.permutation(fit.batch_size)
            for start in range(0, len(order), BATCH_SIZE):
                idx = torch.as_tensor(order[start:start + BATCH_SIZE], device=device)
                graph = fit.slice(idx)
                chart = adapter.coordinates(graph)
                opt.zero_grad(set_to_none=True)
                trace = rollout(model, chart, graph)
                scores = torch.stack([water_score(trace.shares[t], chart, graph, adapter)["total"] for t in ANCHORS])
                loss = anchor_loss(scores / values[idx])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}")
                loss.backward()
                if model.extra.grad is None:
                    raise ValueError("Fault readout disconnected from the rollout objective")
                gate_grad = model.check_gradients()
                if gate_grad is not None:
                    gate_norms.append(gate_grad)
                grad = torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP, error_if_nonfinite=True).item()
                if updates == 0 and grad == 0:
                    raise ValueError("Zero initial task gradient for the fault readout")
                opt.step()
                losses.append(loss.item())
                grad_norms.append(grad)
                updates += 1
        model.eval()
        rows = evaluate(model, adapter, validation, full=False)
        service, log_ratio = selection_metrics(rows, unit_rows)
        if epoch == 0:
            require_same_scores(rows, nominal_val, full=False)
            service, log_ratio = base_rank
        if best is None or (-service, log_ratio) < best:
            best = (-service, log_ratio)
            torch.save({"seed": args.seed, "epoch": epoch, "rung": 3, **model.options,
                        "state_dict": model.export(), **model.checkpoint_metadata()}, checkpoint)
        model.require_frozen()
        history.append({"epoch": epoch, "service_t15": service, "mean_log_ratio_t15": log_ratio,
                        "train_loss": fmean(losses) if losses else None,
                        "first_gradient_norm": grad_norms[0] if grad_norms else None,
                        "readout_norm": model.extra.detach().norm().item(),
                        "max_gate_gradient": max(gate_norms) if gate_norms else None})
        _write_json(args.out / "history.json", history)
        print(f"{args.arm} seed={args.seed} epoch={epoch} service={service} log_ratio={log_ratio:.8g}", flush=True)

    gate_gradients = [h["max_gate_gradient"] for h in history if h["max_gate_gradient"] is not None]
    if gate_gradients and max(gate_gradients) == 0.:
        raise ValueError("The event gate received no task gradient during training")
    ckpt = torch.load(checkpoint, weights_only=True, map_location=device)
    selected = model_factory(base, args.arm).eval()
    selected.load_export(ckpt)
    evaluations = {}
    for split, size in SPLITS.items():
        graph = batch(split)
        replay = {}
        for mode in selected.modes():
            selected.counterfactual(mode)
            replay[mode] = evaluate(selected, adapter, graph, full=True, telemetry=[])
            paired(replay["active"], replay[mode])
        for rows in (*replay.values(), original["evaluations"][split]):
            validate_evaluations(rows, size, full_path=True)
        error = require_same_scores(replay["muted"], original["evaluations"][split], full=True)
        evaluations[split] = {**replay, "nominal_replay_max_error": error}
    _write_json(args.out / "protocol.json", {**provenance, "seed": args.seed, "arm": args.arm,
                "base_checkpoint_sha256": original["checkpoint_sha256"], "base_tensor_sha256": model.base_sha,
                "best_epoch": ckpt["epoch"], "weights_sha256": sha256_file(checkpoint),
                "trainable_parameters": sum(p.numel() for p in params), "history": history, "updates": updates,
                "device": args.device, "determinism": det, "evaluations": evaluations})


def summarize(args):
    controls = read(args.references / "baseline" / "baselines.json")
    runs = {arm: [read(args.root / f"{arm}{s}" / "protocol.json") for s in SEEDS] for arm in ARMS}
    shared = ("train_sha256", "selection_sha256", "refs_sha256", "selection_refs_sha256")
    for arm in ARMS:
        for s, run in zip(SEEDS, runs[arm], strict=True):
            directory = args.root / f"{arm}{s}"
            history = run["history"]
            if (run["seed"] != s or run["arm"] != arm or run["trainable_parameters"] != 384
                    or run["updates"] != 280 or [r["epoch"] for r in history] != list(range(EPOCHS + 1))
                    or run["weights_sha256"] != sha256_file(directory / "best.pt")
                    or run["best_epoch"] != min(history, key=lambda r: (-r["service_t15"], r["mean_log_ratio_t15"]))["epoch"]
                    or any(run[k] != runs["concat"][0][k] for k in shared)
                    or controls["validation_sha256"] != run["selection_sha256"]):
                raise ValueError(f"Invalid frozen run {arm}/{s}")
    for a, b in zip(runs["concat"], runs["action"], strict=True):
        if any(a[k] != b[k] for k in ("base_checkpoint_sha256", "base_tensor_sha256", "seed")):
            raise ValueError("Paired arms do not share the nominal policy")
    result = {}
    for split, size in SPLITS.items():
        result[split] = {}
        control = controls["evaluations"]
        for rows in (control["unit"][split], control["fixed"][split]):
            validate_evaluations(rows, size, full_path=False)
        for arm, records in runs.items():
            active, muted = ([r["evaluations"][split][mode] for r in records] for mode in ("active", "muted"))
            for rows in active + muted:
                validate_evaluations(rows, size, full_path=True)
            n1 = []
            for left, right in zip(active, muted, strict=True):
                l, r = paired(left, right)
                n1.append(fmean(100 * (l[k]["anchors"]["15"]["mean_n1_obj"]
                                       / r[k]["anchors"]["15"]["mean_n1_obj"] - 1) for k in l))
            result[split][arm] = {
                "active_vs_muted": {v: contrast(active, muted, v, SERVICE_TOL_M) for v in VIEWS},
                "active_vs_controls": {label: {v: contrast(active, [control[label][split]] * len(SEEDS),
                                                            v, SERVICE_TOL_M)
                                              for v in ("15", "best_service")} for label in ("unit", "fixed")},
                "delivery": {label: [delivery(r, VIEWS, SERVICE_TOL_M) for r in rows]
                             for label, rows in (("active", active), ("muted", muted))},
                "n1_t15_change_pct_per_seed": n1,
                "late_T11_15": {mode: late_counts([{"evaluations": {split: r}} for r in rows], split,
                                                  SERVICE_TOL_M, 10)
                                for mode, rows in (("active", active), ("muted", muted))},
                "replay_max_errors": [r["evaluations"][split]["nominal_replay_max_error"] for r in records],
            }
    metadata = {arm: [{k: v for k, v in r.items() if k != "evaluations"} for r in rows]
                for arm, rows in runs.items()}
    _write_json(args.out, {"runs": metadata, "fixed_scale": controls["fixed_scale"], "splits": result})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--references", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--base", type=Path, default=REF_ROOT)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--root", type=Path, help="Summarize existing concat0/1 and action0/1 runs")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.root is not None:
        summarize(args)
    elif args.arm is None or args.seed is None:
        p.error("Training requires both --arm and --seed")
    else:
        train(args)


if __name__ == "__main__":
    main()

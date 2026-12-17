"""Paired frozen-policy water experiment: fixed gate vs learned event attention."""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import fmean

import torch

from src.fault_event_gate import EventGate, event_covariance
from train_frozen_fault_readout import (
    EPOCHS, REF_ROOT, SEEDS, SERVICE_TOL_M, SPLITS, VIEWS, FrozenReadout, _write_json,
    contrast, delivery, late_counts, paired, read, sha256_file, train, validate_evaluations,
)

ARMS = ("fixed", "attention")
MODES = ("active", "muted", "mismatch")


class EventReadout(FrozenReadout):
    requires_fault_events = True

    def __init__(self, nominal, arm):
        if arm not in ARMS:
            raise ValueError("Unknown event gate arm")
        super().__init__(nominal, "concat")
        self.event_arm = arm
        self.event_gate = EventGate().to(self.extra) if arm == "attention" else None
        self.mismatch = False
        self.require_frozen()

    def trainable_names(self):
        return super().trainable_names() | {
            f"event_gate.{n}" for n, _ in self.event_gate.named_parameters()
        } if getattr(self, "event_gate", None) is not None else super().trainable_names()

    def checkpoint_metadata(self):
        return {"event_arm": self.event_arm,
                "gate_state_dict": self.event_gate.state_dict() if self.event_gate is not None else None}

    def load_export(self, checkpoint):
        if checkpoint.get("event_arm") != self.event_arm:
            raise ValueError("Fault event checkpoint arm mismatch")
        gate_state = checkpoint["gate_state_dict"]
        if (self.event_gate is None) != (gate_state is None):
            raise ValueError("Fault event checkpoint gate mismatch")
        if self.event_gate is not None:
            self.event_gate.load_state_dict(gate_state, strict=True)
        super().load_export(checkpoint)

    def check_gradients(self):
        if self.event_gate is not None:
            if any(p.grad is None for p in self.event_gate.parameters()):
                raise ValueError("Attention is disconnected from the hydraulic objective")
            return self.event_gate.readout.weight.grad.norm().item()
        return None

    def modes(self):
        return MODES

    def counterfactual(self, mode):
        if mode not in MODES:
            raise ValueError("Unknown fault event intervention")
        self.mismatch = mode == "mismatch"
        super().counterfactual(mode)

    def forward(self, observation, *args):
        if observation.fault_events is None:
            raise ValueError("Event readout did not receive unpooled, paired physics observations")
        covariance, _ = event_covariance(observation.fault_events, self.event_gate, mismatch=self.mismatch)
        return super().forward(replace(observation, fault_covariance=covariance), *args)


def check_run(folder, arm, seed, *, mode_names, param_count):
    run = read(folder / "protocol.json")
    history = run["history"]
    if (run["arm"] != arm or run["seed"] != seed or run["updates"] != EPOCHS * 8
            or run["trainable_parameters"] != param_count
            or run["weights_sha256"] != sha256_file(folder / "best.pt")
            or [row["epoch"] for row in history] != list(range(EPOCHS + 1))
            or run["best_epoch"] != min(history, key=lambda r: (-r["service_t15"], r["mean_log_ratio_t15"]))["epoch"]):
        raise ValueError(f"Mismatched training artifact: {folder}")
    for split, count in SPLITS.items():
        replay = run["evaluations"][split]
        for mode in mode_names:
            validate_evaluations(replay[mode], count, full_path=True)
            paired(replay["active"], replay[mode])
        if not 0 <= replay["nominal_replay_max_error"] <= 1e-9:
            raise ValueError(f"Replay no longer matches the nominal base: {folder}")
    return run


def _compare(left, right):
    n1 = []
    for rows_a, rows_b in zip(left, right, strict=True):
        a, b = paired(rows_a, rows_b)
        values = [(a[k]["anchors"]["15"], b[k]["anchors"]["15"]) for k in a]
        scores = [100 * (x["mean_n1_obj"] / y["mean_n1_obj"] - 1) for x, y in values
                  if max(x["nom_max_deficit"], y["nom_max_deficit"]) <= SERVICE_TOL_M]
        n1.append(fmean(scores) if scores else None)
    return {"views": {v: contrast(left, right, v, SERVICE_TOL_M) for v in VIEWS},
            "joint_service_n1_pct_per_seed": n1}


def summarize(args):
    runs = {a: [check_run(args.root / f"{a}{s}", a, s, mode_names=MODES,
                          param_count=416 if a == "attention" else 384) for s in SEEDS] for a in ARMS}
    runs["uniform"] = [check_run(args.uniform / f"concat{s}", "concat", s, mode_names=("active", "muted"),
                                 param_count=384) for s in SEEDS]
    frozen = ("train_sha256", "selection_sha256", "refs_sha256", "selection_refs_sha256",
              "base_checkpoint_sha256", "base_tensor_sha256")
    for f, a, u in zip(runs["fixed"], runs["attention"], runs["uniform"], strict=True):
        if any(f[k] != a[k] or f[k] != u[k] for k in frozen):
            raise ValueError("New and archived arms do not share the frozen paired protocol")
        if max(x["max_gate_gradient"] for x in a["history"][1:]) <= 0:
            raise ValueError("The learned gate did not receive a task gradient")

    splits = {}
    for split in SPLITS:
        def rows(arm, mode):
            return [r["evaluations"][split][mode] for r in runs[arm]]

        f, a, u = (rows(arm, "active") for arm in (*ARMS, "uniform"))
        splits[split] = {
            "attention_vs_fixed": _compare(a, f),
            "fixed_vs_uniform": _compare(f, u),
            "attention_vs_uniform": _compare(a, u),
            "arms": {arm: {
                "active_vs_mismatch": _compare(rows(arm, "active"), rows(arm, "mismatch")),
                "active_vs_nominal": _compare(rows(arm, "active"), rows(arm, "muted")),
                "service_and_objective": {mode: [delivery(r, VIEWS, SERVICE_TOL_M) for r in rows(arm, mode)]
                                          for mode in MODES},
                "late": {mode: late_counts([{"evaluations": {split: r}} for r in rows(arm, mode)],
                                           split, SERVICE_TOL_M, 10) for mode in MODES},
                "nominal_replay_max_error": max(r["evaluations"][split]["nominal_replay_max_error"]
                                                for r in runs[arm]),
            } for arm in ARMS},
        }
    _write_json(args.out, {"splits": splits, "runs": {
        arm: [{k: v for k, v in record.items() if k != "evaluations"} for record in records]
        for arm, records in runs.items()}})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--references", type=Path, required=True)
    p.add_argument("--base", type=Path, default=REF_ROOT)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--root", type=Path, help="Summarize trained gates under this directory")
    p.add_argument("--uniform", type=Path, help="Existing frozen uniform concat0/1 run directory")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.root is not None:
        if args.uniform is None:
            p.error("Summary requires the archived uniform run directory")
        summarize(args)
    elif args.arm is None or args.seed is None:
        p.error("Training requires both --arm and --seed")
    else:
        train(args, model_factory=EventReadout)


if __name__ == "__main__":
    main()

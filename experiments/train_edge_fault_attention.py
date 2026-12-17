"""Run a matched local/shared fault-event assignment experiment on lab."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call

from src.edge_fault_attention import EdgeFaultAttention
from train_fault_event_gate import _compare, check_run
from train_frozen_fault_readout import (
    BATCH_SIZE, EPOCHS, REF_ROOT, SEEDS, SERVICE_TOL_M, SPLITS, VIEWS, FrozenReadout,
    HydraulicTransportFeedback, _chunks, _write_json, datasets, delivery, late_counts,
    read_arm, restore, rollout, train,
)

ARMS = ("edge", "shared")
PREVIOUS = Path("/mnt/data/Zhangxuheng/bioai_fault_event_gate_20261211_E8npRM/fit")


class EdgeEventReadout(FrozenReadout):
    requires_fault_events = True

    def __init__(self, nominal, arm):
        if arm not in ARMS:
            raise ValueError("Unknown edge event arm")
        super().__init__(nominal, "concat")
        self.edge_arm = arm
        self.gate = EdgeFaultAttention(nominal.readout.in_features).to(self.extra)
        self.pooled = False
        self.capture = None
        self.require_frozen()

    def trainable_names(self):
        keys = super().trainable_names()
        if hasattr(self, "gate"):
            keys |= {f"gate.{name}" for name, _ in self.gate.named_parameters()}
        return keys

    def checkpoint_metadata(self):
        return {"edge_event_arm": self.edge_arm, "edge_gate_state": self.gate.state_dict()}

    def load_export(self, saved):
        if saved.get("edge_event_arm") != self.edge_arm:
            raise ValueError("Edge event checkpoint arm mismatch")
        self.gate.load_state_dict(saved["edge_gate_state"], strict=True)
        super().load_export(saved)

    def check_gradients(self):
        if any(p.grad is None for p in self.gate.parameters()):
            raise ValueError("Edge event attention is disconnected from the task objective")
        return self.gate.query.weight.grad.norm().item()

    def modes(self):
        return ("active", "muted", "pooled") if self.edge_arm == "edge" else ("active", "muted")

    def counterfactual(self, mode):
        if mode not in self.modes():
            raise ValueError("Unknown edge event intervention")
        self.pooled = mode == "pooled"
        super().counterfactual(mode)

    def forward(self, observation, topology, *args):
        if observation.fault_events is None:
            raise ValueError("Edge attention requires the individual fault events")

        def read_events(transfer, weight, source, edge):
            if self.muted:
                return edge.new_zeros((edge.size(0), edge.size(1), source.size(1), source.size(3)))
            response, alpha = self.gate(transfer, weight, source, edge, observation.fault_events,
                                        topology.edge_mask, shared=self.pooled or self.edge_arm == "shared")
            if self.capture is not None:
                self.capture(alpha, topology.edge_mask)
            return response

        return functional_call(self.policy, {self.key: self.weight()}, (observation, topology, *args),
                               {"event_reader": read_events})


def summarize(args):
    runs = {arm: [check_run(args.root / f"{arm}{s}", arm, s, param_count=688,
                            mode_names=("active", "muted", "pooled") if arm == "edge" else ("active", "muted"))
                  for s in SEEDS] for arm in ARMS}
    for arm, count in (("fixed", 384), ("attention", 416)):
        runs[arm] = [check_run(args.previous / f"{arm}{s}", arm, s, param_count=count,
                               mode_names=("active", "muted", "mismatch")) for s in SEEDS]
    shared = ("train_sha256", "selection_sha256", "refs_sha256", "selection_refs_sha256",
              "base_checkpoint_sha256", "base_tensor_sha256")
    for group in zip(*(runs[a] for a in (*ARMS, "fixed", "attention")), strict=True):
        if any(r[k] != group[0][k] for k in shared for r in group[1:]):
            raise ValueError("New and archived runs do not match the frozen paired protocol")
        for new in group[:2]:
            if max(row["max_gate_gradient"] for row in new["history"][1:]) <= 0:
                raise ValueError("An assignment gate did not receive a task gradient")
    splits = {}
    for split in SPLITS:
        def rows(arm, mode="active"):
            return [r["evaluations"][split][mode] for r in runs[arm]]

        edge, shared_rows, fixed, old_attention = (rows(arm) for arm in (*ARMS, "fixed", "attention"))
        splits[split] = {
            "edge_vs_shared": _compare(edge, shared_rows),
            "edge_vs_pooled": _compare(edge, rows("edge", "pooled")),
            "edge_vs_fixed": _compare(edge, fixed),
            "edge_vs_old_attention": _compare(edge, old_attention),
            "shared_vs_fixed": _compare(shared_rows, fixed),
            "delivery": {arm: [delivery(r, VIEWS, SERVICE_TOL_M) for r in rows(arm)]
                         for arm in (*ARMS, "fixed", "attention")},
            "late": {arm: late_counts([{"evaluations": {split: r}} for r in rows(arm)], split, SERVICE_TOL_M, 10)
                     for arm in (*ARMS, "fixed", "attention")},
            "late_edge_pooled": late_counts([{"evaluations": {split: r}} for r in rows("edge", "pooled")],
                                            split, SERVICE_TOL_M, 10),
            "nominal_replay_max_error": max(r["evaluations"][split]["nominal_replay_max_error"]
                                            for arm in ARMS for r in runs[arm]),
        }
    _write_json(args.out, {"splits": splits, "runs": {
        arm: [{k: v for k, v in record.items() if k != "evaluations"} for record in rs]
        for arm, rs in runs.items()}})


@torch.no_grad()
def diagnose(root, out):
    stats = {}
    adapter = HydraulicTransportFeedback()
    specs = datasets._split_specs("water", False)
    device = torch.device("cpu")
    for seed in SEEDS:
        original = read_arm(REF_ROOT, "water", seed, EPOCHS)
        nominal = restore(REF_ROOT / f"water{seed}" / f"best_e{EPOCHS}.pt", original, device)
        run = check_run(root / f"edge{seed}", "edge", seed, param_count=688, mode_names=("active", "muted", "pooled"))
        model = EdgeEventReadout(nominal, "edge").eval()
        model.load_export(torch.load(root / f"edge{seed}/best.pt", weights_only=True, map_location=device))
        if model.base_sha != run["base_tensor_sha256"]:
            raise ValueError("Gate diagnostic policy fingerprint mismatch")
        stats[str(seed)] = {}
        for split, graphs in SPLITS.items():
            dispersion = []

            def capture(alpha, live):
                count = live.sum(-1, keepdim=True).clamp_min(1)
                center = alpha.sum(dim=1, keepdim=True) / count[..., None]
                delta = 50 * (alpha - center).abs().sum(-1)
                dispersion.extend(((delta * live).sum(-1) / count.squeeze(-1)).tolist())

            model.capture = capture
            batch = datasets.generate_synthetic_water_dataset(**specs[split], dtype=torch.float64)
            for graph in _chunks(batch, BATCH_SIZE):
                rollout(model, adapter.coordinates(graph), graph)
            if len(dispersion) != graphs * 15 or not np.isfinite(dispersion).all():
                raise ValueError("Missing or nonfinite edge attention dispersion")
            stats[str(seed)][split] = {"states": len(dispersion),
                                       "median_tv_pct": float(np.median(dispersion)),
                                       "max_tv_pct": float(np.max(dispersion))}
    _write_json(out, stats)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--references", type=Path, required=True)
    p.add_argument("--base", type=Path, default=REF_ROOT)
    p.add_argument("--previous", type=Path, default=PREVIOUS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--root", type=Path, help="Read the trained runs under this directory")
    p.add_argument("--diagnose", action="store_true", help="Measure cross-edge weight dispersion")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.root is not None:
        if args.diagnose:
            diagnose(args.root, args.out)
        else:
            summarize(args)
    elif args.arm is None or args.seed is None or args.diagnose:
        p.error("Training requires --arm and --seed; diagnostics require --root")
    else:
        train(args, model_factory=EdgeEventReadout)


if __name__ == "__main__":
    main()

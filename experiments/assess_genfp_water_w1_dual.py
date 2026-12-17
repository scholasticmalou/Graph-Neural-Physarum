"""Evaluate D1 learning arms and Unit on frozen original and independent W1 panels."""

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from run_neural_physarum_v2 import BATCH_SIZE, _chunks, _write_json
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file
from src.genfp_rollout import run_genfp
from src.hanoi_hydraulics import track_gga_calls
from src.material_update import material_mirror_step
from src.neural_physarum_v2 import uniform_native_shares
from train_genfp_boundary_exposure import PANEL_HASH
from train_genfp_boundary_heads import SERVICE_TOL_M, STEPS, load_panels
from train_genfp_water_w1_dual import (ARMS, WEIGHTS, DualCase, archived_model, demand_ledger,
                                     make_model, synchronize)


PANEL_HASHES = {"original": PANEL_HASH,
                "independent": "745bcfcce7f2cec88b86f16755bb975a9bd0e5a05832f3aebef86c28bcf4caa7"}
FIELDS = ("total", "nom_obj", "nom_diss_kw", "nom_max_deficit", "mean_n1_obj", "mean_n1_diss_kw",
          "worst_n1_diss_kw", "n1_service_rate", "n1_max_deficit")


def score_row(result, index):
    row = {name: result[name][index].item() for name in FIELDS}
    if not all(torch.isfinite(result[name][index]) for name in FIELDS):
        raise FloatingPointError("Nonfinite exact evaluation value")
    return row


def identity(graph, i, case):
    return {"graph": batch_fingerprint(graph.slice(slice(i, i+1))),
            "available_failures": int(case.fault_count[i]),
            "excluded_pipes": int((graph.edge_mask & ~graph.non_bridge_mask).sum(-1)[i])}


def move_row(shares):
    delta = .5 * (shares[1:] - shares[:-1]).abs().sum(-1)
    return {"step_moves": delta.tolist(), "cumulative": delta.sum(0).tolist(),
            "net": (.5 * (shares[-1] - shares[0]).abs().sum(-1)).tolist()}


@torch.no_grad()
def learned(model, graph, weight, device, *, keep_path):
    rows, usage = [], []
    for g in _chunks(graph, BATCH_SIZE):
        case = DualCase(g, weight)
        elapsed = []
        synchronize(device)
        tick = perf_counter()
        with track_gga_calls() as calls:
            trace = case.trace(model)
        synchronize(device)
        elapsed.append(perf_counter()-tick)
        demand_ledger(case, model, calls, policy=True)
        for x in trace.shares:
            case.chart.require_feasible(x, atol=1e-12)
        moves = move_row(torch.stack(trace.shares))
        tick = perf_counter()
        with track_gga_calls() as scoring:
            scores = [case.score(x) for x in (trace.shares if keep_path else trace.shares[-1:])]
        synchronize(device)
        elapsed.append(perf_counter()-tick)
        demand_ledger(case, model, scoring, policy=False, anchors=len(scores))
        for i in range(g.batch_size):
            rows.append({**identity(g, i, case), "scores": [score_row(s, i) for s in scores],
                         "cumulative_move": moves["cumulative"][i], "net_move": moves["net"][i],
                         "step_moves": [v[i] for v in moves["step_moves"]]})
        usage.append({"graphs": g.batch_size, "policy": calls.to_dict(), "adjoint_policy_rhs": 0,
                      "policy_seconds": elapsed[0], "score": scoring.to_dict(), "score_seconds": elapsed[1]})
    return {"rows": rows, "usage": usage}


class UnitLedger:
    def __init__(self, case):
        self.adapter = case.adapter
        self.coordinates = case.adapter.coordinates
        self.trial = 0
        self.attempts = 0
        self.finished = {}
        self.attempt_stats = []

    def candidate(self, *args, **kwargs):
        self.trial += 1
        return material_mirror_step(*args, **kwargs)

    def evaluate_for_update(self, shares, graph, *, material_atol):
        self.attempts += 1
        start = perf_counter()
        with track_gga_calls() as calls:
            feedback = self.adapter.evaluate_for_update(shares, graph, material_atol=material_atol)
        self.finished[self.trial] = (score_row(feedback.scores, 0), shares.detach())
        self.attempt_stats.append({"trial": self.trial, "gga": calls.to_dict(), "seconds": perf_counter()-start})
        return feedback


@torch.no_grad()
def analytic(graph, weight, device):
    rows = []
    for g in _chunks(graph, 1):
        case = DualCase(g, weight)
        chart = case.chart
        x = uniform_native_shares(chart)
        ledger = UnitLedger(case)
        synchronize(device)
        tick = perf_counter()
        run = run_genfp(ledger, g, x, steps=STEPS, service_tol_m=SERVICE_TOL_M,
                       candidate_solver=ledger.candidate)
        synchronize(device)
        elapsed = perf_counter()-tick
        trial, path = 0, [ledger.finished[0]]
        for s in run.trace:
            trial += s.trials
            if s.status == "accepted":
                path.append(ledger.finished[trial])
        if (trial != ledger.trial or len(ledger.finished) > ledger.attempts
                or not torch.equal(path[-1][1], run.last.shares)
                or score_row(run.last.feedback.scores, 0) != path[-1][0]):
            raise ValueError("Analytic accepted terminal does not match the ledger")
        moves = move_row(torch.stack([x for _, x in path]))
        rows.append({**identity(g, 0, case), "scores": [s for s, _ in path],
                     "cumulative_move": moves["cumulative"][0], "net_move": moves["net"][0],
                     "step_moves": [r[0] for r in moves["step_moves"]], "attempts": ledger.attempts,
                     "scored_attempts": ledger.attempt_stats, "trace": [asdict(s) for s in run.trace],
                     "seconds": elapsed})
    return {"rows": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panels", type=Path, required=True)
    p.add_argument("--panel", choices=tuple(PANEL_HASHES), required=True)
    p.add_argument("--split", choices=("id", "ood"), required=True)
    p.add_argument("--arm", choices=(*ARMS, "unit", "archived_probe"), required=True)
    p.add_argument("--weight", type=float, choices=WEIGHTS, nargs="+", default=WEIGHTS)
    p.add_argument("--seed", type=int, choices=(0, 1), default=0)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if sha256_file(a.panels) != PANEL_HASHES[a.panel]:
        raise ValueError("Wrong frozen panel")
    if a.out.exists() or (a.arm != "unit" and a.checkpoint is None):
        p.error("Expected a new output path and a checkpoint for a neural arm")
    if a.arm == "archived_probe" and tuple(a.weight) != (0.,):
        p.error("The original W1 anchor is nominal only")
    torch.set_num_threads(1)
    enable_strict_determinism(3 + 100 * a.seed)
    device = torch.device(a.device)
    panels, _, _, _ = load_panels(a.panels, device)
    model = None
    weight_hash = None
    if a.arm == "archived_probe":
        model = archived_model(a.checkpoint, "probe", a.seed, device, dual=False)
        weight_hash = sha256_file(a.checkpoint / f"probe{a.seed}" / "e24.pt")
    elif a.arm in ARMS:
        model = make_model(a.arm, device)
        model.load_state_dict(torch.load(a.checkpoint, map_location=device, weights_only=True))
        model.eval()
        weight_hash = sha256_file(a.checkpoint)
    cells = []
    for weight in a.weight:
        for head, graph in enumerate(panels[a.split]):
            score = (analytic(graph, weight, device) if model is None else
                     learned(model, graph, weight, device, keep_path=a.arm != "archived_probe"))
            cells.append({"weight": weight, "head": head, **score})
            print(f"{a.panel}/{a.split} {a.arm}/{a.seed} weight={weight:g} head={head} "
                  f"n={len(score['rows'])}", flush=True)
    _write_json(a.out, {"panel": a.panel, "split": a.split, "arm": a.arm, "seed": a.seed,
                        "device": a.device, "panel_sha256": PANEL_HASHES[a.panel],
                        "weight_sha256": weight_hash, "cells": cells})


if __name__ == "__main__":
    main()

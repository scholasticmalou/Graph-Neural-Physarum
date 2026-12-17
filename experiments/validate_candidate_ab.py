"""Strict §5.3 Candidate Validation Suite for Change A (Water/Linear active_cap8) & Change B (Exchange V2.1).

Implements every methodological requirement from GENFP_AB_REVIEW_2026-12-07.md §5.3:
  1. Evaluates on BOTH existing regression splits (24 Water / 48 Linear) AND brand-new frozen i.i.d.
     synthetic holdout splits (never used for diagnosis or model selection), archiving split SHA-256.
  2. Proper two-way (seed x size-stratified graph) paired bootstrap CI95 — preserves graph/seed
     dependence and NEVER treats S*G trajectories as S*G independent graphs.
  3. Separately reports LAST and BEST_SERVICE (computed strictly on prefix 0..k) with explicit
     2x2 feasibility contingency counts (both, cand_only, base_only, neither) and paired objective
     gap restricted to the exact jointly-feasible intersection.
  4. Runs single uninterrupted 50-step trajectories (warm_start=False matching exact 15-step protocol),
     recording snapshots at k in {5, 15, 30, 50} (T15 metrics match 15-step rollout bit-for-bit!).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import diagnose_genfp_equilibrium_50step as eq50
import run_genfp as runner
import run_genfp_factorized as lin_fac
import run_genfp_factorized_water as wat_fac
from src.datasets import generate_delaunay_dataset, recommended_fullcover_scenarios
from src.determinism import batch_fingerprint, enable_strict_determinism, model_weights_sha256, sha256_file
from src.genfp_exchange import ExchangeStrengthGNN, material_exchange_step
from src.genfp_factorized import ConstantGlobalScalePolicy, FactorizedResponsePolicy, bind_response
from src.genfp_rollout import Backtracking, compute_initial_step_scale, run_genfp
from src.hanoi_hydraulics import generate_synthetic_water_dataset
from src.transport_feedback import HydraulicTransportFeedback, LinearTransportFeedback


DTYPE = torch.float64
SERVICE_TOL_M = 1e-4
CHECKPOINTS = (5, 15, 30, 50)

# Brand-new frozen i.i.d. synthetic holdout splits (NEVER used for training, selection, or diagnosis!)
FRESH_WATER_SPECS = (
    ("small", 12, 18, 26, 712071, 3),
    ("large", 12, 34, 42, 712072, 3),
)
FRESH_LINEAR_SPECS = (
    ("small", 12, 18, 24, 712081),
    ("large", 12, 48, 52, 712082),
)
FRESH_LINEAR_SPARSE_SEED = 712083


def _sparse_view_seeded(batch, index: int, sparse_seed: int):
    nodes = batch.node_mask[0].nonzero().flatten().tolist()
    edges = batch.edge_mask[0].nonzero().flatten().numpy()
    target = 3 * len(nodes) // 2
    order = np.random.default_rng(np.random.SeedSequence([sparse_seed, index])).permutation(edges)
    parent = {v: v for v in nodes}

    def root(v):
        while parent[v] != v:
            v = parent[v]
        return v

    chosen, other = [], []
    for edge in order:
        u, v = (root(n) for n in batch.edge_index[0, :, int(edge)].tolist())
        if u != v:
            parent[v] = u
            chosen.append(int(edge))
        else:
            other.append(int(edge))
    if len(chosen) != len(nodes) - 1:
        raise ValueError("Parent graph is not connected")
    mask = torch.zeros_like(batch.edge_mask)
    mask[0, chosen + other[: target - len(chosen)]] = True
    return replace(batch, edge_mask=mask)


def _split_sha256(items: List[dict]) -> str:
    h = hashlib.sha256()
    for it in items:
        h.update(f"{it.get('density', 'water')}:{it['size']}:{it['index']}:{it['inputs_sha256']}\n".encode("utf-8"))
    return h.hexdigest()


def _load_fresh_water_items(device: torch.device) -> List[dict]:
    items = []
    for size, n, lo, hi, seed, k in FRESH_WATER_SPECS:
        batch = generate_synthetic_water_dataset(n, lo, hi, seed=seed, num_scenarios=k, dtype=DTYPE)
        for idx, g in enumerate(runner._graphs(batch)):
            items.append({
                "size": size,
                "index": idx,
                "nodes": int(g.node_mask.sum()),
                "edges": int(g.edge_mask.sum()),
                "inputs_sha256": batch_fingerprint(g),
                "graph": g.to(device),
            })
    return items


def _load_fresh_linear_items(device: torch.device) -> List[dict]:
    items = []
    for size, count, lo, hi, seed in FRESH_LINEAR_SPECS:
        batch = generate_delaunay_dataset(
            count, lo, hi, regime="multicommodity_fullcover", seed=seed, dtype=DTYPE,
            num_scenarios=16 if size == "small" else recommended_fullcover_scenarios(hi),
        )
        for local, parent in enumerate(runner._graphs(batch)):
            ordinal = local + (count if size == "large" else 0)
            for density, view in (
                ("dense", parent),
                ("sparse", _sparse_view_seeded(parent, ordinal, FRESH_LINEAR_SPARSE_SEED)),
            ):
                items.append({
                    "size": size,
                    "density": density,
                    "index": local,
                    "nodes": int(view.node_mask.sum()),
                    "edges": int(view.edge_mask.sum()),
                    "inputs_sha256": batch_fingerprint(view),
                    "graph": view.to(device),
                })
    return items


def _load_factorized_policy(ckpt_path: Path, device: torch.device):
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    scale = float(saved["global_meta"]["scale"]) if "global_meta" in saved else float(saved["fixed_scale"])
    gp = ConstantGlobalScalePolicy(scale).to(device=device, dtype=DTYPE).eval()
    pol = FactorizedResponsePolicy(
        gp,
        rel_width=int(saved["width"]),
        freeze_global=True,
        feature_mode=str(saved.get("feature_mode", "universal_dyn7")),
        relative_head_mode=str(saved.get("relative_head_mode", "pointwise")),
    ).to(device=device, dtype=DTYPE)
    pol.load_state_dict(saved["state_dict"], strict=True)
    assert model_weights_sha256(pol) == saved["weight_sha256"]
    pol.eval()
    return pol, {
        "checkpoint_sha256": sha256_file(ckpt_path),
        "weight_sha256": saved["weight_sha256"],
        "step_scale_mode": saved.get("step_scale_mode", "span"),
        "selection_mode": saved.get("selection_mode", "unknown"),
        "fixed_scale": scale,
    }


def _load_exchange_policy(ckpt_path: Path, device: torch.device):
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = ExchangeStrengthGNN(
        width=int(saved["width"]),
        alpha_0=float(saved["alpha_0"]),
        kappa=float(saved["kappa"]),
        use_node_participation=bool(saved.get("use_node_participation", True)),
        node_log_bound=float(saved.get("node_log_bound", 0.5)),
        max_local_log=saved.get("max_local_log", 1.0),
        participation_norm=str(saved.get("participation_norm", "unweighted")),
    ).to(device=device, dtype=DTYPE)
    model.load_state_dict(saved["state_dict"], strict=True)
    assert model_weights_sha256(model) == saved["weight_sha256"]
    model.eval()
    return model, {
        "checkpoint_sha256": sha256_file(ckpt_path),
        "weight_sha256": saved["weight_sha256"],
        "participation_norm": str(saved.get("participation_norm", "unweighted")),
        "step_scale_mode": saved.get("step_scale_mode", "span"),
        "alpha_0": float(saved["alpha_0"]),
    }


def _state_record(chart, shares: torch.Tensor, fb, service_tol_m: float) -> dict:
    has_def = "nom_max_deficit" in fb.scores
    deficit = float(fb.scores["nom_max_deficit"].item()) if has_def else 0.0
    feas = bool(deficit <= service_tol_m) if (service_tol_m > 0.0 and has_def) else bool(fb.service_feasible.item())
    return {
        "shares": shares.detach().clone(),
        "objective": float(fb.objective.item()),
        "service_feasible": feas,
        "nom_max_deficit": deficit,
        "exch": eq50.compute_exchange_residual(chart, shares, fb),
    }


def _build_snapshots(states: List[dict], trace_trials: List[int], trace_statuses: List[str], mask: torch.Tensor) -> dict:
    cum_trials = [0]
    for tr in trace_trials:
        cum_trials.append(cum_trials[-1] + int(tr))
    accepted_total = len(states) - 1
    terminal_status = trace_statuses[-1] if trace_statuses else "none"

    snaps = {}
    for k in CHECKPOINTS:
        idx = min(k, accepted_total)
        cur = states[idx]
        prev = states[max(0, idx - 1)]
        if idx == 0 or k > accepted_total:
            step_l1 = 0.0
            step_linf = 0.0
        else:
            diff = (cur["shares"] - prev["shares"])[mask].abs()
            step_l1 = float(diff.sum().item())
            step_linf = float(diff.max().item())

        # Prefix best_service strictly over states[0..idx]
        bs_obj = None
        bs_def = None
        for st in states[: idx + 1]:
            if st["service_feasible"]:
                if bs_obj is None or st["objective"] < bs_obj:
                    bs_obj = st["objective"]
                    bs_def = st["nom_max_deficit"]

        stopped_by_k = (accepted_total < k) and (terminal_status != "accepted")
        ex = cur["exch"]
        if ex["norm_g"] <= eq50.NEAR_EQ_NORM_TOL:
            regime = "near_equilibrium"
        elif stopped_by_k:
            regime = "backtracking_stopped"
        else:
            regime = "budget_full_imbalanced"
        stalled = bool(step_l1 < eq50.STALL_L1_TOL and ex["norm_g"] > eq50.STALL_HIGH_EXCH_TOL)

        # Cumulative trials through step k (or termination if stopped earlier)
        trial_idx = min(k, len(trace_trials))
        snaps[str(k)] = {
            "actual_step": idx,
            "objective": cur["objective"],
            "service_feasible": cur["service_feasible"],
            "nom_max_deficit": cur["nom_max_deficit"],
            "best_service_feasible": bs_obj is not None,
            "best_service_objective": bs_obj,
            "best_service_deficit": bs_def,
            "step_l1": step_l1,
            "step_linf": step_linf,
            "cum_trials": int(cum_trials[trial_idx]),
            "exch_raw": ex["raw"],
            "exch_norm_g": ex["norm_g"],
            "exch_rel_J": ex["rel_J"],
            "regime": regime,
            "stalled_high_imbalance": stalled,
        }
    return {
        "accepted_steps": accepted_total,
        "terminal_status": terminal_status,
        "total_trials": int(cum_trials[-1]),
        "initial_objective": states[0]["objective"],
        "initial_exch_norm_g": states[0]["exch"]["norm_g"],
        "checkpoints": snaps,
    }


@torch.no_grad()
def _trace_mirror(
    adapter, graph, policy, *, steps: int = 50, warm_start: bool = False,
    step_scale_mode: str = "span", service_tol_m: float = 0.0,
) -> dict:
    chart = adapter.coordinates(graph)
    shares0 = runner._initial(adapter, graph)
    inner = bind_response(policy, graph)
    states: List[dict] = []

    def observed_policy(ch, sh, fb):
        states.append(_state_record(ch, sh, fb, service_tol_m))
        if inner is None:
            return torch.ones_like(sh.double())
        return inner(ch, sh, fb)

    res = run_genfp(
        adapter, graph, shares0, steps=steps, response_policy=observed_policy,
        service_tol_m=service_tol_m, warm_start=warm_start, step_scale_mode=step_scale_mode,
    )
    accepted_total = int(sum(1 for t in res.trace if t.status == "accepted"))
    if len(states) == accepted_total:
        states.append(_state_record(chart, res.last.shares, res.last.feedback, service_tol_m))
    return _build_snapshots(
        states,
        [int(t.trials) for t in res.trace],
        [t.status for t in res.trace],
        chart.edge_mask,
    )


@torch.no_grad()
def _trace_exchange(
    adapter, graph, model: ExchangeStrengthGNN | None, *, alpha_0: float = 1.5,
    steps: int = 50, warm_start: bool = False, step_scale_mode: str = "span",
) -> dict:
    chart = adapter.coordinates(graph)
    atol = 1e-10
    shares = runner._initial(adapter, graph)
    fb = adapter.evaluate_for_update(shares, graph, material_atol=atol)
    mask = chart.edge_mask[0]
    valid_idx = torch.nonzero(mask, as_tuple=False).flatten()
    policy = None if model is None else model.bind_rollout(graph)
    bt = Backtracking()

    states = [_state_record(chart, shares, fb, 0.0)]
    trace_trials: List[int] = []
    trace_statuses: List[str] = []
    start_level = 0

    for _ in range(steps):
        g, left = fb.share_benefit, fb.left_share_benefit
        eta0 = compute_initial_step_scale(
            chart, shares, g, left_share_benefit=left,
            initial_scale=bt.initial_scale, mode=step_scale_mode,
        )
        if policy is None:
            x_v = shares[0].double()[valid_idx]
            W = alpha_0 * (x_v[:, None] * x_v[None, :])
            W.fill_diagonal_(0.0)
        else:
            W = policy(chart, shares, fb)

        status = "exhausted"
        step_trials = 0
        for i in range(start_level, bt.max_trials):
            step_trials = i + 1 - start_level
            eta = eta0 * (bt.shrink ** i)
            try:
                cand = material_exchange_step(chart, shares, g, W, left_share_benefit=left, eta=eta, input_atol=atol)
                y = cand.shares
                if (y - shares).abs().max().item() <= 2e-12:
                    status = "stationary"
                    break
                ev = adapter.evaluate_for_update(y, graph, material_atol=atol)
            except Exception:
                continue
            delta = chart.to_shares(ev.native_design) - chart.to_shares(fb.native_design)
            gain = fb.directional_gain(delta).item()
            old, new = fb.objective.item(), ev.objective.item()
            if gain > 0.0 and new < old and new <= old - bt.armijo * gain:
                shares, fb = y, ev
                status = "accepted"
                if warm_start:
                    start_level = max(0, i - 1)
                break
        trace_trials.append(step_trials)
        trace_statuses.append(status)
        if status == "accepted":
            states.append(_state_record(chart, shares, fb, 0.0))
        else:
            break

    return _build_snapshots(states, trace_trials, trace_statuses, chart.edge_mask)


def _paired_bootstrap_2way(a: np.ndarray, b: np.ndarray, sizes: np.ndarray, *, seed: int = 712099) -> dict:
    """Two-way (seed x size-stratified graph) paired bootstrap CI95. a, b shape [S, G]."""
    S, G = a.shape
    if G == 0:
        return {"graphs": 0, "seeds": S, "mean_rel_pct": None, "ci95_pct": [None, None]}
    rng = np.random.default_rng(seed)
    n_boot = 10000
    seed_samples = rng.integers(0, S, size=(n_boot, S))
    groups = [np.flatnonzero(sizes == sz) for sz in sorted(set(sizes))]
    graph_samples = np.concatenate([rng.choice(grp, size=(n_boot, len(grp))) for grp in groups], axis=1)
    a_s = a[seed_samples[:, :, None], graph_samples[:, None, :]].mean(1)
    b_s = b[seed_samples[:, :, None], graph_samples[:, None, :]].mean(1)
    ci95 = np.quantile((100.0 * (a_s / b_s - 1.0)).mean(-1), [0.025, 0.975]).tolist()
    per_graph = 100.0 * (a.mean(0) / b.mean(0) - 1.0)
    per_seed = (100.0 * (a / b - 1.0)).mean(-1)
    rel_sg = 100.0 * (a / b - 1.0)
    return {
        "graphs": int(G),
        "seeds": int(S),
        "mean_rel_pct": float(per_graph.mean()),
        "median_rel_pct": float(np.median(per_graph)),
        "ci95_pct": [float(ci95[0]), float(ci95[1])],
        "graph_wins": int((per_graph < 0.0).sum()),
        "p90_rel_pct": float(np.percentile(per_graph, 90)),
        "p95_rel_pct": float(np.percentile(per_graph, 95)),
        "max_rel_pct": float(per_graph.max()),
        "gt_2pct_graphs": int((per_graph > 2.0).sum()),
        "gt_5pct_graphs": int((per_graph > 5.0).sum()),
        "any_sg_gt_2pct": int((rel_sg > 2.0).sum()),
        "any_sg_gt_5pct": int((rel_sg > 5.0).sum()),
        "per_seed_mean_pct": [float(x) for x in per_seed.tolist()],
        "seed_wins": int((per_seed < 0.0).sum()),
    }


def _align_seed_matrices(a_runs: List[List[dict]], b_runs: List[List[dict]]):
    if len(b_runs) == 1 and len(a_runs) > 1:
        b_runs = b_runs * len(a_runs)
    if len(a_runs) == 1 and len(b_runs) > 1:
        a_runs = a_runs * len(b_runs)
    if len(a_runs) != len(b_runs):
        raise ValueError("Seed count mismatch")
    return a_runs, b_runs


def _compare_linear_at_k(a_runs: List[List[dict]], b_runs: List[List[dict]], k: int) -> Dict[str, dict]:
    a_runs, b_runs = _align_seed_matrices(a_runs, b_runs)
    out = {}
    ks = str(k)
    for stratum in ("dense", "sparse", "all"):
        a_tot, b_tot, a_tri, b_tri = [], [], [], []
        sizes = None
        for ra, rb in zip(a_runs, b_runs):
            sa = [r for r in ra if stratum == "all" or r["density"] == stratum]
            sb = [r for r in rb if stratum == "all" or r["density"] == stratum]
            assert [r["inputs_sha256"] for r in sa] == [r["inputs_sha256"] for r in sb]
            sizes = np.array([r["size"] for r in sa])
            a_tot.append([r["checkpoints"][ks]["objective"] for r in sa])
            b_tot.append([r["checkpoints"][ks]["objective"] for r in sb])
            a_tri.append([r["checkpoints"][ks]["cum_trials"] for r in sa])
            b_tri.append([r["checkpoints"][ks]["cum_trials"] for r in sb])
        st = _paired_bootstrap_2way(np.asarray(a_tot, dtype=np.float64), np.asarray(b_tot, dtype=np.float64), sizes)
        st["mean_trials_a"] = float(np.mean(a_tri))
        st["mean_trials_b"] = float(np.mean(b_tri))
        out[stratum] = st
    return out


def _compare_water_at_k(a_runs: List[List[dict]], b_runs: List[List[dict]], k: int) -> dict:
    a_runs, b_runs = _align_seed_matrices(a_runs, b_runs)
    ks = str(k)
    S = len(a_runs)
    G = len(a_runs[0])
    sizes = np.array([r["size"] for r in a_runs[0]])
    for ra, rb in zip(a_runs, b_runs):
        assert [r["inputs_sha256"] for r in ra] == [r["inputs_sha256"] for r in rb]

    a_last = np.array([[r["checkpoints"][ks]["objective"] for r in ra] for ra in a_runs], dtype=np.float64)
    b_last = np.array([[r["checkpoints"][ks]["objective"] for r in rb] for rb in b_runs], dtype=np.float64)
    a_feas = np.array([[bool(r["checkpoints"][ks]["service_feasible"]) for r in ra] for ra in a_runs], dtype=bool)
    b_feas = np.array([[bool(r["checkpoints"][ks]["service_feasible"]) for r in rb] for rb in b_runs], dtype=bool)
    a_bs_feas = np.array([[bool(r["checkpoints"][ks]["best_service_feasible"]) for r in ra] for ra in a_runs], dtype=bool)
    b_bs_feas = np.array([[bool(r["checkpoints"][ks]["best_service_feasible"]) for r in rb] for rb in b_runs], dtype=bool)
    a_tri = np.array([[r["checkpoints"][ks]["cum_trials"] for r in ra] for ra in a_runs], dtype=np.float64)
    b_tri = np.array([[r["checkpoints"][ks]["cum_trials"] for r in rb] for rb in b_runs], dtype=np.float64)

    def _contingency(fa: np.ndarray, fb: np.ndarray) -> dict:
        return {
            "total_trajectories": int(fa.size),
            "both_feasible": int((fa & fb).sum()),
            "cand_only_feasible": int((fa & ~fb).sum()),
            "base_only_feasible": int((~fa & fb).sum()),
            "neither_feasible": int((~fa & ~fb).sum()),
            "cand_feas_rate": float(fa.mean()),
            "base_feas_rate": float(fb.mean()),
            "graphs_all_seeds_both_feasible": int((fa & fb).all(axis=0).sum()),
            "graphs_any_seed_cand_only": int((fa & ~fb).any(axis=0).sum()),
            "graphs_any_seed_base_only": int((~fa & fb).any(axis=0).sum()),
        }

    # LAST: full paired stats + exact jointly-feasible-all-seeds graph intersection
    last_all = _paired_bootstrap_2way(a_last, b_last, sizes)
    last_all["mean_trials_a"] = float(a_tri.mean())
    last_all["mean_trials_b"] = float(b_tri.mean())
    last_both_g = (a_feas & b_feas).all(axis=0)
    last_joint_feas = _paired_bootstrap_2way(a_last[:, last_both_g], b_last[:, last_both_g], sizes[last_both_g])

    # BEST_SERVICE: exact jointly-feasible intersection (graphs where all seeds feasible for both A & B)
    # Plus trajectory-level paired mean over exact (s, g) where both A & B have best_service_feasible
    a_bs_raw = np.array([
        [np.nan if r["checkpoints"][ks]["best_service_objective"] is None else float(r["checkpoints"][ks]["best_service_objective"]) for r in ra]
        for ra in a_runs
    ], dtype=np.float64)
    b_bs_raw = np.array([
        [np.nan if r["checkpoints"][ks]["best_service_objective"] is None else float(r["checkpoints"][ks]["best_service_objective"]) for r in rb]
        for rb in b_runs
    ], dtype=np.float64)
    bs_both_g = (a_bs_feas & b_bs_feas).all(axis=0)
    bs_joint_graphs = _paired_bootstrap_2way(a_bs_raw[:, bs_both_g], b_bs_raw[:, bs_both_g], sizes[bs_both_g])
    bs_both_sg = a_bs_feas & b_bs_feas
    bs_traj_rel = 100.0 * (a_bs_raw[bs_both_sg] / b_bs_raw[bs_both_sg] - 1.0) if bs_both_sg.any() else np.array([])

    return {
        "last": {
            "all_graphs": last_all,
            "jointly_feasible_all_seeds": last_joint_feas,
            "feasibility_2x2": _contingency(a_feas, b_feas),
        },
        "best_service": {
            "jointly_feasible_all_seeds": bs_joint_graphs,
            "jointly_feasible_traj_count": int(bs_both_sg.sum()),
            "jointly_feasible_traj_mean_rel_pct": float(bs_traj_rel.mean()) if bs_traj_rel.size else None,
            "feasibility_2x2": _contingency(a_bs_feas, b_bs_feas),
        },
    }


def _summarize_dynamics(runs: List[List[dict]]) -> dict:
    out = {}
    for k in CHECKPOINTS:
        ks = str(k)
        snaps = [r["checkpoints"][ks] for run in runs for r in run]
        n = len(snaps)
        ex = np.array([s["exch_norm_g"] for s in snaps], dtype=np.float64)
        out[ks] = {
            "n_traj": n,
            "near_eq_count": int(sum(s["regime"] == "near_equilibrium" for s in snaps)),
            "near_eq_rate": float(np.mean([s["regime"] == "near_equilibrium" for s in snaps])),
            "bt_stopped_count": int(sum(s["regime"] == "backtracking_stopped" for s in snaps)),
            "budget_imbal_count": int(sum(s["regime"] == "budget_full_imbalanced" for s in snaps)),
            "stalled_hi_count": int(sum(s["stalled_high_imbalance"] for s in snaps)),
            "stalled_hi_rate": float(np.mean([s["stalled_high_imbalance"] for s in snaps])),
            "feas_last_rate": float(np.mean([s["service_feasible"] for s in snaps])),
            "feas_bs_rate": float(np.mean([s["best_service_feasible"] for s in snaps])),
            "median_exch_norm_g": float(np.median(ex)),
            "p90_exch_norm_g": float(np.percentile(ex, 90)),
            "mean_trials": float(np.mean([s["cum_trials"] for s in snaps])),
        }
    return out


def _eval_linear_split(items: List[dict], methods: dict, *, steps: int, warm_start: bool) -> dict:
    adapter = LinearTransportFeedback(gamma=0.5, lambda_fail=0.5)
    raw = {}
    for name, spec in methods.items():
        kind = spec["kind"]
        mode = spec.get("step_scale_mode", "span")
        runs = []
        if kind == "mirror_det":
            pol = spec["policy"]
            rows = []
            for it in items:
                tr = _trace_mirror(adapter, it["graph"], pol, steps=steps, warm_start=warm_start, step_scale_mode=mode)
                tr.update(density=it["density"], size=it["size"], index=it["index"], inputs_sha256=it["inputs_sha256"])
                rows.append(tr)
            runs.append(rows)
        elif kind == "mirror_seeds":
            for pol in spec["policies"]:
                rows = []
                for it in items:
                    tr = _trace_mirror(adapter, it["graph"], pol, steps=steps, warm_start=warm_start, step_scale_mode=mode)
                    tr.update(density=it["density"], size=it["size"], index=it["index"], inputs_sha256=it["inputs_sha256"])
                    rows.append(tr)
                runs.append(rows)
        elif kind == "exchange_det":
            rows = []
            for it in items:
                tr = _trace_exchange(
                    adapter, it["graph"], None, alpha_0=spec["alpha_0"],
                    steps=steps, warm_start=warm_start, step_scale_mode=mode,
                )
                tr.update(density=it["density"], size=it["size"], index=it["index"], inputs_sha256=it["inputs_sha256"])
                rows.append(tr)
            runs.append(rows)
        elif kind == "exchange_seeds":
            for model in spec["models"]:
                rows = []
                for it in items:
                    tr = _trace_exchange(
                        adapter, it["graph"], model, alpha_0=model.alpha_0,
                        steps=steps, warm_start=warm_start, step_scale_mode=mode,
                    )
                    tr.update(density=it["density"], size=it["size"], index=it["index"], inputs_sha256=it["inputs_sha256"])
                    rows.append(tr)
                runs.append(rows)
        raw[name] = runs
        dyn = _summarize_dynamics(runs)
        print(
            f"  [{name:20s}] T15 tri={dyn['15']['mean_trials']:4.1f} eq={dyn['15']['near_eq_rate']*100:5.1f}% | "
            f"T50 tri={dyn['50']['mean_trials']:5.1f} eq={dyn['50']['near_eq_rate']*100:5.1f}% "
            f"stalled_hi={dyn['50']['stalled_hi_count']}/{dyn['50']['n_traj']} P90_exch={dyn['50']['p90_exch_norm_g']:.3f}",
            flush=True,
        )
    return raw


def _run_mode_linear_b(args, device: torch.device, seeds: List[int]) -> dict:
    ckpt_hashes = {}
    dyn7_pols, v21_mods, v2fix_mods, oldv2_mods = [], [], [], []
    for s in seeds:
        p, h = _load_factorized_policy(args.dyn7_dir / f"seed{s}" / "policy.pt", device)
        dyn7_pols.append(p)
        ckpt_hashes[f"dyn7_seed{s}"] = h
        m, h = _load_exchange_policy(args.v21_dir / f"seed{s}" / "policy.pt", device)
        v21_mods.append(m)
        ckpt_hashes[f"v21_xlse_seed{s}"] = h
        m, h = _load_exchange_policy(args.v2fix_dir / f"seed{s}" / "policy.pt", device)
        v2fix_mods.append(m)
        ckpt_hashes[f"v2_fixedvjp_seed{s}"] = h
        if args.old_v2_dir is not None:
            m, h = _load_exchange_policy(args.old_v2_dir / f"seed{s}" / "policy.pt", device)
            oldv2_mods.append(m)
            ckpt_hashes[f"v2_old_seed{s}"] = h

    fix15 = ConstantGlobalScalePolicy(1.5).to(device=device, dtype=DTYPE).eval()
    methods = {
        "mirror_unit": {"kind": "mirror_det", "policy": None, "step_scale_mode": "span"},
        "mirror_fixed15": {"kind": "mirror_det", "policy": fix15, "step_scale_mode": "span"},
        "exchange_ref15": {"kind": "exchange_det", "alpha_0": 1.5, "step_scale_mode": "span"},
        "dyn7": {"kind": "mirror_seeds", "policies": dyn7_pols, "step_scale_mode": "span"},
        "v2_fixedvjp": {"kind": "exchange_seeds", "models": v2fix_mods, "step_scale_mode": "span"},
        "v21_xlse": {"kind": "exchange_seeds", "models": v21_mods, "step_scale_mode": "span"},
    }
    if oldv2_mods:
        methods["v2_old"] = {"kind": "exchange_seeds", "models": oldv2_mods, "step_scale_mode": "span"}

    splits = {
        "regression_48": lin_fac._load_transfer_val_items(device),
        "fresh_iid_48": _load_fresh_linear_items(device),
    }

    pairs = [
        ("v21_xlse", "v2_fixedvjp"),
        ("v21_xlse", "dyn7"),
        ("v2_fixedvjp", "dyn7"),
        ("v21_xlse", "exchange_ref15"),
        ("v2_fixedvjp", "exchange_ref15"),
        ("v21_xlse", "mirror_fixed15"),
        ("v21_xlse", "mirror_unit"),
        ("dyn7", "mirror_fixed15"),
    ]
    if oldv2_mods:
        pairs.extend([("v2_fixedvjp", "v2_old"), ("v21_xlse", "v2_old")])

    out_splits = {}
    for split_name, items in splits.items():
        print(f"\n================ LINEAR B SPLIT: {split_name} (n={len(items)}) ================", flush=True)
        raw = _eval_linear_split(items, methods, steps=args.steps, warm_start=args.warm_start)
        comps_15 = {f"{a}_vs_{b}": _compare_linear_at_k(raw[a], raw[b], 15) for a, b in pairs}
        comps_50 = {f"{a}_vs_{b}": _compare_linear_at_k(raw[a], raw[b], 50) for a, b in pairs}
        for key in ("v21_xlse_vs_v2_fixedvjp", "v21_xlse_vs_dyn7", "v2_fixedvjp_vs_dyn7", "v21_xlse_vs_exchange_ref15"):
            print(f"\n  [T15 {split_name}] {key}:", flush=True)
            for den in ("dense", "sparse", "all"):
                c = comps_15[key][den]
                print(
                    f"    {den:6s}: mean={c['mean_rel_pct']:+.3f}% CI95=[{c['ci95_pct'][0]:+.3f}%, {c['ci95_pct'][1]:+.3f}%] "
                    f"wins={c['graph_wins']}/{c['graphs']} sw={c['seed_wins']}/{c['seeds']} "
                    f"seeds={[round(x, 3) for x in c['per_seed_mean_pct']]} max={c['max_rel_pct']:+.2f}% "
                    f"tri={c['mean_trials_a']:.1f} vs {c['mean_trials_b']:.1f}",
                    flush=True,
                )
        out_splits[split_name] = {
            "split_sha256": _split_sha256(items),
            "n_graphs": len(items),
            "dynamics": {m: _summarize_dynamics(raw[m]) for m in raw},
            "comparisons_T15": comps_15,
            "comparisons_T50": comps_50,
            "raw_runs": raw,
        }
    return {"mode": "linear-b", "checkpoint_hashes": ckpt_hashes, "splits": out_splits}


def _run_mode_water_a(args, device: torch.device, seeds: List[int]) -> dict:
    adapter = HydraulicTransportFeedback(lambda_fail=0.5)
    ckpt_hashes = {}
    ac8_pols, span_pols = [], []
    for s in seeds:
        p, h = _load_factorized_policy(args.water_ac8_dir / f"seed{s}" / "policy.pt", device)
        ac8_pols.append(p)
        ckpt_hashes[f"water_ac8_dyn7_seed{s}"] = h
        if args.water_span_dir is not None:
            p, h = _load_factorized_policy(args.water_span_dir / f"seed{s}" / "policy.pt", device)
            span_pols.append(p)
            ckpt_hashes[f"water_span_dyn7_seed{s}"] = h

    c_ac8 = float(args.c_ac8)
    c_span = float(args.c_span)
    fix_ac8 = ConstantGlobalScalePolicy(c_ac8).to(device=device, dtype=DTYPE).eval()
    fix_span = ConstantGlobalScalePolicy(c_span).to(device=device, dtype=DTYPE).eval()

    methods = {
        "unit_span": {"kind": "mirror_det", "policy": None, "step_scale_mode": "span"},
        "fixed_span": {"kind": "mirror_det", "policy": fix_span, "step_scale_mode": "span"},
        "unit_ac8": {"kind": "mirror_det", "policy": None, "step_scale_mode": "active_cap8"},
        "fixed_ac8": {"kind": "mirror_det", "policy": fix_ac8, "step_scale_mode": "active_cap8"},
        "dyn7_ac8": {"kind": "mirror_seeds", "policies": ac8_pols, "step_scale_mode": "active_cap8"},
    }
    if span_pols:
        methods["dyn7_span"] = {"kind": "mirror_seeds", "policies": span_pols, "step_scale_mode": "span"}

    splits = {
        "regression_24": wat_fac._load_water_tval_items(device),
        "fresh_iid_24": _load_fresh_water_items(device),
    }

    pairs = [
        ("dyn7_ac8", "fixed_ac8"),
        ("dyn7_ac8", "unit_ac8"),
        ("fixed_ac8", "unit_ac8"),
        ("fixed_ac8", "fixed_span"),
        ("unit_ac8", "unit_span"),
        ("dyn7_ac8", "fixed_span"),
        ("dyn7_ac8", "unit_span"),
    ]
    if span_pols:
        pairs.extend([("dyn7_ac8", "dyn7_span"), ("dyn7_span", "fixed_span")])

    out_splits = {}
    for split_name, items in splits.items():
        print(f"\n================ WATER A SPLIT: {split_name} (n={len(items)}) ================", flush=True)
        raw = {}
        for name, spec in methods.items():
            mode = spec["step_scale_mode"]
            runs = []
            pols = [spec["policy"]] if spec["kind"] == "mirror_det" else spec["policies"]
            for pol in pols:
                rows = []
                for it in items:
                    tr = _trace_mirror(
                        adapter, it["graph"], pol, steps=args.steps,
                        warm_start=args.warm_start, step_scale_mode=mode, service_tol_m=SERVICE_TOL_M,
                    )
                    tr.update(size=it["size"], index=it["index"], inputs_sha256=it["inputs_sha256"])
                    rows.append(tr)
                runs.append(rows)
            raw[name] = runs
            dyn = _summarize_dynamics(runs)
            print(
                f"  [{name:12s}] T15 feas(L={dyn['15']['feas_last_rate']*100:5.1f}%, BS={dyn['15']['feas_bs_rate']*100:5.1f}%) "
                f"tri={dyn['15']['mean_trials']:4.1f} | T50 feas(L={dyn['50']['feas_last_rate']*100:5.1f}%, BS={dyn['50']['feas_bs_rate']*100:5.1f}%) "
                f"eq={dyn['50']['near_eq_rate']*100:5.1f}% stall={dyn['50']['stalled_hi_count']}/{dyn['50']['n_traj']} "
                f"P90={dyn['50']['p90_exch_norm_g']:.3f} tri={dyn['50']['mean_trials']:5.1f}",
                flush=True,
            )

        comps_15 = {f"{a}_vs_{b}": _compare_water_at_k(raw[a], raw[b], 15) for a, b in pairs}
        comps_50 = {f"{a}_vs_{b}": _compare_water_at_k(raw[a], raw[b], 50) for a, b in pairs}
        for key in ("dyn7_ac8_vs_fixed_ac8", "dyn7_ac8_vs_unit_ac8", "fixed_ac8_vs_fixed_span", "dyn7_ac8_vs_dyn7_span"):
            if key not in comps_15:
                continue
            c = comps_15[key]
            la = c["last"]["all_graphs"]
            lf = c["last"]["feasibility_2x2"]
            bs = c["best_service"]["jointly_feasible_all_seeds"]
            bf = c["best_service"]["feasibility_2x2"]
            print(
                f"\n  [T15 {split_name}] {key}:\n"
                f"    LAST: mean={la['mean_rel_pct']:+.3f}% CI95=[{la['ci95_pct'][0]:+.3f}%, {la['ci95_pct'][1]:+.3f}%] "
                f"wins={la['graph_wins']}/{la['graphs']} sw={la['seed_wins']}/{la['seeds']} "
                f"feas2x2(both={lf['both_feasible']}, cand={lf['cand_only_feasible']}, base={lf['base_only_feasible']}, none={lf['neither_feasible']}) "
                f"tri={la['mean_trials_a']:.1f} vs {la['mean_trials_b']:.1f}\n"
                f"    BEST: joint_g={bs['graphs']}/24 mean={bs['mean_rel_pct']} CI95={bs['ci95_pct']} "
                f"feas2x2(both={bf['both_feasible']}, cand={bf['cand_only_feasible']}, base={bf['base_only_feasible']}, none={bf['neither_feasible']})",
                flush=True,
            )

        out_splits[split_name] = {
            "split_sha256": _split_sha256(items),
            "n_graphs": len(items),
            "c_ac8": c_ac8,
            "c_span": c_span,
            "dynamics": {m: _summarize_dynamics(raw[m]) for m in raw},
            "comparisons_T15": comps_15,
            "comparisons_T50": comps_50,
            "raw_runs": raw,
        }
    return {"mode": "water-a", "checkpoint_hashes": ckpt_hashes, "splits": out_splits}


def _run_mode_linear_a_noninf(args, device: torch.device, seeds: List[int]) -> dict:
    ckpt_hashes = {}
    dyn7_pols = []
    for s in seeds:
        p, h = _load_factorized_policy(args.dyn7_dir / f"seed{s}" / "policy.pt", device)
        dyn7_pols.append(p)
        ckpt_hashes[f"dyn7_seed{s}"] = h

    fix15 = ConstantGlobalScalePolicy(1.5).to(device=device, dtype=DTYPE).eval()
    methods = {
        "unit_span": {"kind": "mirror_det", "policy": None, "step_scale_mode": "span"},
        "unit_ac8": {"kind": "mirror_det", "policy": None, "step_scale_mode": "active_cap8"},
        "fixed15_span": {"kind": "mirror_det", "policy": fix15, "step_scale_mode": "span"},
        "fixed15_ac8": {"kind": "mirror_det", "policy": fix15, "step_scale_mode": "active_cap8"},
        "dyn7_span": {"kind": "mirror_seeds", "policies": dyn7_pols, "step_scale_mode": "span"},
        "dyn7_ac8": {"kind": "mirror_seeds", "policies": dyn7_pols, "step_scale_mode": "active_cap8"},
    }
    splits = {
        "regression_48": lin_fac._load_transfer_val_items(device),
        "fresh_iid_48": _load_fresh_linear_items(device),
    }
    pairs = [
        ("unit_ac8", "unit_span"),
        ("fixed15_ac8", "fixed15_span"),
        ("dyn7_ac8", "dyn7_span"),
        ("dyn7_ac8", "fixed15_ac8"),
    ]
    out_splits = {}
    for split_name, items in splits.items():
        print(f"\n================ LINEAR A NON-INFERIORITY: {split_name} (n={len(items)}) ================", flush=True)
        raw = _eval_linear_split(items, methods, steps=args.steps, warm_start=args.warm_start)
        comps_15 = {f"{a}_vs_{b}": _compare_linear_at_k(raw[a], raw[b], 15) for a, b in pairs}
        comps_50 = {f"{a}_vs_{b}": _compare_linear_at_k(raw[a], raw[b], 50) for a, b in pairs}
        for key in ("unit_ac8_vs_unit_span", "fixed15_ac8_vs_fixed15_span", "dyn7_ac8_vs_dyn7_span"):
            print(f"\n  [T15 {split_name}] {key}:", flush=True)
            for den in ("dense", "sparse", "all"):
                c = comps_15[key][den]
                print(
                    f"    {den:6s}: mean={c['mean_rel_pct']:+.4f}% CI95=[{c['ci95_pct'][0]:+.4f}%, {c['ci95_pct'][1]:+.4f}%] "
                    f"max={c['max_rel_pct']:+.3f}% tri={c['mean_trials_a']:.1f} vs {c['mean_trials_b']:.1f}",
                    flush=True,
                )
        out_splits[split_name] = {
            "split_sha256": _split_sha256(items),
            "n_graphs": len(items),
            "dynamics": {m: _summarize_dynamics(raw[m]) for m in raw},
            "comparisons_T15": comps_15,
            "comparisons_T50": comps_50,
            "raw_runs": raw,
        }
    return {"mode": "linear-a-noninferiority", "checkpoint_hashes": ckpt_hashes, "splits": out_splits}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("linear-b", "water-a", "linear-a-noninferiority"))
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--warm-start", action="store_true", help="Default False matches exact 15-step protocol.")
    parser.add_argument("--dyn7-dir", type=Path, default=None)
    parser.add_argument("--v21-dir", type=Path, default=None)
    parser.add_argument("--v2fix-dir", type=Path, default=None)
    parser.add_argument("--old-v2-dir", type=Path, default=None)
    parser.add_argument("--water-ac8-dir", type=Path, default=None)
    parser.add_argument("--water-span-dir", type=Path, default=None)
    parser.add_argument("--c-ac8", type=float, default=1.5)
    parser.add_argument("--c-span", type=float, default=1.5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    det = enable_strict_determinism(0)
    device = torch.device("cpu")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    source_hashes = {
        name: sha256_file(ROOT / "src" / f"{name}.py")
        for name in ("genfp_rollout", "genfp_exchange", "genfp_factorized", "material_coordinates", "transport_feedback")
    }
    source_hashes["validate_script"] = sha256_file(Path(__file__))

    if args.mode == "linear-b":
        payload = _run_mode_linear_b(args, device, seeds)
    elif args.mode == "water-a":
        payload = _run_mode_water_a(args, device, seeds)
    else:
        payload = _run_mode_linear_a_noninf(args, device, seeds)

    payload.update({
        "schema": "genfp_candidate_validation_ab_v1",
        "warm_start": bool(args.warm_start),
        "steps": int(args.steps),
        "seeds": seeds,
        "determinism": det,
        "source_sha256": source_hashes,
    })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved validation report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

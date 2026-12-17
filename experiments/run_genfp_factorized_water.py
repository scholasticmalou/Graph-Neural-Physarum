"""Cross-domain verification of factorized GenFP (fixed c* + zero-mean-log relative head) on Nonlinear Water Hydraulics.

Strictly uses the frozen Water protocol (`HydraulicTransportFeedback`, `service_tol_m=1e-4`, 15 steps):
  - Training:    64 synthetic water graphs (N in [16, 26], seed=1101, 2 scenarios) — IDENTICAL to run_genfp.py!
  - Selection:   20 synthetic water graphs (N in [16, 26], seed=2202, 2 scenarios) — IDENTICAL to run_genfp.py!
  - Independent synthetic water transfer-validation (for gating ONLY, never trained on):
      24 synthetic water graphs (12 small N in [18, 26] seed=612071 + 12 large N in [34, 42] seed=612072, 3 scenarios)
  - Untouched holdout suites (evaluated ONLY if validation gates pass):
      ID N22 (24), OOD N42 (16), and 5 real cities (hanoi, pescara, zhijiang, modena, balerma).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_genfp as runner
from src.determinism import batch_fingerprint, enable_strict_determinism, model_weights_sha256, sha256_file
from src.genfp_factorized import (
    RELATIVE_HEAD_MODES,
    ConstantGlobalScalePolicy,
    FactorizedResponsePolicy,
    bind_response,
)
from src.genfp_policy import terminal_objective
from src.genfp_rollout import STEP_SCALE_MODES, run_genfp
from src.hanoi_hydraulics import generate_synthetic_water_dataset
from src.transport_feedback import HydraulicTransportFeedback


SCHEMA = "genfp_factorized_water_v1"
DTYPE = torch.float64
SERVICE_TOL_M = 1e-4
WATER_SCALE_GRID = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
WATER_TVAL_SPECS = (
    ("small", 12, 18, 26, 612071, 3),
    ("large", 12, 34, 42, 612072, 3),
)


def _run_water_graph(
    adapter, graph, policy, *, steps: int = 15, warm_start: bool = False,
    log_var_sink: list | None = None, step_scale_mode: str = "span",
):
    shares = runner._initial(adapter, graph)
    bound = bind_response(policy, graph, log_var_sink=log_var_sink)
    return run_genfp(
        adapter, graph, shares, steps=steps, response_policy=bound,
        service_tol_m=SERVICE_TOL_M, warm_start=warm_start, step_scale_mode=step_scale_mode,
    )


def _is_better_water_val(cur: dict, best: dict | None, selection_mode: str) -> bool:
    """Unified Water validation selection rule shared by fixed-scale sweep AND neural training."""
    if best is None:
        return True
    if selection_mode == "feas_norm":
        if cur["feas_count"] != best["feas_count"]:
            return cur["feas_count"] > best["feas_count"]
        return cur["norm_obj"] < best["norm_obj"]
    return cur["raw_obj"] < best["raw_obj"]


def _is_feasible(feedback) -> bool:
    return float(feedback.scores["nom_max_deficit"].item()) <= SERVICE_TOL_M


def _load_water_train_val(device: torch.device):
    specs = runner._split_specs("water", smoke=False)
    train_batch = generate_synthetic_water_dataset(**specs["train"], dtype=DTYPE).to(device)
    val_batch = generate_synthetic_water_dataset(**specs["validation"], dtype=DTYPE).to(device)
    return train_batch, val_batch


def _load_water_tval_items(device: torch.device):
    items = []
    for size, n, lo, hi, seed, k in WATER_TVAL_SPECS:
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


@torch.no_grad()
def _eval_water_items(adapter, items, policy, *, steps: int = 15, warm_start: bool = False, step_scale_mode: str = "span"):
    rows = []
    for item in items:
        res = _run_water_graph(
            adapter, item["graph"], policy, steps=steps, warm_start=warm_start, step_scale_mode=step_scale_mode,
        )
        fb = res.last.feedback
        tot = float(fb.objective.item())
        bs = res.best_service
        rows.append({
            "size": item["size"],
            "index": item["index"],
            "nodes": item["nodes"],
            "edges": item["edges"],
            "inputs_sha256": item["inputs_sha256"],
            "total": tot,
            "feasible": _is_feasible(fb),
            "nom_max_deficit": float(fb.scores["nom_max_deficit"].item()),
            "best_service_feasible": bs is not None,
            "best_service_total": None if bs is None else float(bs.feedback.objective.item()),
            "best_service_deficit": None if bs is None else float(bs.feedback.scores["nom_max_deficit"].item()),
            "tries": [int(t.trials) for t in res.trace],
            "accepted": int(sum(t.status == "accepted" for t in res.trace)),
            "failures": int(sum(t.failures for t in res.trace)),
            "material_residual": float(abs(res.last.shares.sum().item() - 1.0)),
        })
    return rows


@torch.no_grad()
def _val_metrics(adapter, val_graphs, policy, *, steps: int = 15, val_denominators=None, step_scale_mode: str = "span"):
    objs, ratios, feas_cnt, max_def = [], [], 0, 0.0
    for idx, g in enumerate(val_graphs):
        res = _run_water_graph(adapter, g, policy, steps=steps, step_scale_mode=step_scale_mode)
        fb = res.last.feedback
        obj = float(fb.objective.item())
        objs.append(obj)
        if val_denominators is not None:
            ratios.append(obj / val_denominators[idx])
        if _is_feasible(fb):
            feas_cnt += 1
        max_def = max(max_def, float(fb.scores["nom_max_deficit"].item()))
    n = len(val_graphs)
    return {
        "raw_obj": float(statistics.mean(objs)),
        "norm_obj": float(statistics.mean(ratios)) if ratios else float(statistics.mean(objs)),
        "feas_count": int(feas_cnt),
        "feas_rate": float(feas_cnt / max(n, 1)),
        "max_deficit": float(max_def),
    }


@torch.no_grad()
def _val_mean(adapter, val_graphs, policy, *, steps: int = 15):
    m = _val_metrics(adapter, val_graphs, policy, steps=steps)
    return m["raw_obj"], m["feas_rate"]


def _mode_sweep_fixed(args, device: torch.device) -> None:
    det = enable_strict_determinism(0)
    adapter = HydraulicTransportFeedback(lambda_fail=0.5)
    _, val_batch = _load_water_train_val(device)
    val_graphs = list(runner._graphs(val_batch))
    tval_items = _load_water_tval_items(device)

    # Fixed per-graph normalization denominators from Unit under the active step_scale_mode
    with torch.no_grad():
        val_denominators = [
            max(1e-12, abs(_run_water_graph(adapter, g, None, steps=args.steps, step_scale_mode=args.step_scale_mode).last.feedback.objective.item()))
            for g in val_graphs
        ]

    scales = {}
    best_scale, best_m = None, None
    best_raw_scale, best_raw_val = None, float("inf")
    for c in WATER_SCALE_GRID:
        pol = None if c == 1.0 else ConstantGlobalScalePolicy(c).to(device=device, dtype=DTYPE).eval()
        cur_m = _val_metrics(
            adapter, val_graphs, pol, steps=args.steps,
            val_denominators=val_denominators, step_scale_mode=args.step_scale_mode,
        )
        trows = _eval_water_items(adapter, tval_items, pol, steps=args.steps, step_scale_mode=args.step_scale_mode)
        key = "unit" if c == 1.0 else f"fixed_{c:g}"
        mean_trials = float(np.mean([sum(r["tries"]) for r in trows]))
        tval_feas = float(np.mean([1.0 if r["feasible"] else 0.0 for r in trows]))
        tval_bs_feas = float(np.mean([1.0 if r["best_service_feasible"] else 0.0 for r in trows]))
        scales[key] = {
            "scale": c,
            "train_val_objective": cur_m["raw_obj"],
            "train_val_norm_objective": cur_m["norm_obj"],
            "train_val_feasible_count": cur_m["feas_count"],
            "train_val_feasible_rate": cur_m["feas_rate"],
            "train_val_max_deficit": cur_m["max_deficit"],
            "tval_feasible_rate": tval_feas,
            "tval_best_service_feasible_rate": tval_bs_feas,
            "tval_mean_trials": mean_trials,
            "transfer_val": trows,
        }
        if _is_better_water_val(cur_m, best_m, args.selection_mode):
            best_m, best_scale = cur_m, c
        if cur_m["raw_obj"] < best_raw_val:
            best_raw_val, best_raw_scale = cur_m["raw_obj"], c
        print(
            f"  [water sweep ({args.step_scale_mode}) c={c:3.1f}] val_feas={cur_m['feas_count']}/{len(val_graphs)} "
            f"({100*cur_m['feas_rate']:5.1f}%) val_norm={cur_m['norm_obj']:.6f} val_raw={cur_m['raw_obj']:8.2f} | "
            f"tval_feas(last/bs)={100*tval_feas:5.1f}%/{100*tval_bs_feas:5.1f}% trials={mean_trials:4.1f}",
            flush=True,
        )

    unit_rows = scales["unit"]["transfer_val"]
    u_by_k = {(r["size"], r["index"]): r["total"] for r in unit_rows}
    summary = {}
    for key, blk in scales.items():
        if key == "unit":
            continue
        rels = np.array([100.0 * (r["total"] / u_by_k[(r["size"], r["index"])] - 1.0) for r in blk["transfer_val"]])
        summary[key] = {
            "mean_rel_pct": float(rels.mean()),
            "median_rel_pct": float(np.median(rels)),
            "max_rel_pct": float(rels.max()),
            "wins": int((rels < 0.0).sum()),
            "graphs": int(len(rels)),
            "tval_feasible_rate": blk["tval_feasible_rate"],
            "tval_best_service_feasible_rate": blk["tval_best_service_feasible_rate"],
            "tval_mean_trials": blk["tval_mean_trials"],
        }
        print(
            f"  [water vs unit {key:9s}] mean={rels.mean():+6.2f}% med={np.median(rels):+6.2f}% "
            f"max={rels.max():+6.2f}% wins={(rels < 0).sum()}/{len(rels)} feas={100*blk['tval_feasible_rate']:5.1f}% trials={blk['tval_mean_trials']:4.1f}",
            flush=True,
        )

    # Legacy raw-objective parsimonious rule kept separately (never confused with selected c*)
    u_val = scales["unit"]["train_val_objective"]
    gain_max = max(0.0, u_val - best_raw_val)
    legacy_parsimonious = best_raw_scale
    if gain_max > 1e-12:
        for c in sorted(WATER_SCALE_GRID):
            k = "unit" if c == 1.0 else f"fixed_{c:g}"
            if (u_val - scales[k]["train_val_objective"]) >= 0.85 * gain_max:
                legacy_parsimonious = c
                break

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "water_fixed_scale_sweep.json"
    out_path.write_text(
        json.dumps({
            "schema": SCHEMA,
            "step_scale_mode": args.step_scale_mode,
            "selection_mode": args.selection_mode,
            "warm_start_eval": False,
            "determinism": det,
            "selected_scale_c_star": best_scale,
            "selected_val_metrics": best_m,
            "best_train_val_scale": best_scale,
            "legacy_raw_best_scale": best_raw_scale,
            "legacy_parsimonious_85pct_raw_scale": legacy_parsimonious,
            "summary_vs_unit": summary,
            "scales": scales,
        }, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"Saved water sweep ({args.step_scale_mode}, sel={args.selection_mode}) -> {out_path} "
        f"(selected c*={best_scale}, feas={best_m['feas_count']}/{len(val_graphs)}, norm={best_m['norm_obj']:.6f}; "
        f"legacy_raw_best={best_raw_scale}, legacy_pars85={legacy_parsimonious})",
        flush=True,
    )


def _mode_train_relative(args, device: torch.device) -> None:
    det = enable_strict_determinism(args.seed)
    adapter = HydraulicTransportFeedback(lambda_fail=0.5)
    train_batch, val_batch = _load_water_train_val(device)
    tval_items = _load_water_tval_items(device)
    train_graphs = list(runner._graphs(train_batch))
    val_graphs = list(runner._graphs(val_batch))

    gp = ConstantGlobalScalePolicy(args.fixed_scale).to(device=device, dtype=DTYPE).eval()
    model = FactorizedResponsePolicy(
        gp, rel_width=args.width, freeze_global=True, feature_mode=args.feature_mode,
        relative_head_mode=args.relative_head,
    ).to(device=device, dtype=DTYPE)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=args.lr)

    with torch.no_grad():
        denominators = [
            max(1e-12, abs(_run_water_graph(adapter, g, None, steps=args.steps, step_scale_mode=args.step_scale_mode).last.feedback.objective.item()))
            for g in train_graphs
        ]
        val_denominators = [
            max(1e-12, abs(_run_water_graph(adapter, g, None, steps=args.steps, step_scale_mode=args.step_scale_mode).last.feedback.objective.item()))
            for g in val_graphs
        ]

    best_m = _val_metrics(
        adapter, val_graphs, model, steps=args.steps,
        val_denominators=val_denominators, step_scale_mode=args.step_scale_mode,
    )
    selected_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history = [{
        "epoch": 0,
        "validation_objective": best_m["raw_obj"],
        "validation_norm_objective": best_m["norm_obj"],
        "validation_feasible_count": best_m["feas_count"],
        "validation_feasible_rate": best_m["feas_rate"],
        "validation_max_deficit": best_m["max_deficit"],
        "optimizer_steps": 0,
    }]
    print(
        f"epoch=0 feas={best_m['feas_count']}/{len(val_graphs)} ({100*best_m['feas_rate']:.1f}%) "
        f"norm={best_m['norm_obj']:.6f} raw={best_m['raw_obj']:.2f} sel={args.selection_mode}",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        count, train_scores, reg_vals = 0, [], []
        for i in torch.randperm(len(train_graphs), device="cpu").tolist():
            optimizer.zero_grad(set_to_none=True)
            sink = [] if args.var_reg > 0.0 else None
            res = _run_water_graph(
                adapter, train_graphs[i], model, steps=args.steps,
                log_var_sink=sink, step_scale_mode=args.step_scale_mode,
            )
            base_loss = (terminal_objective(res.last) / denominators[i]).mean()
            if sink:
                reg = torch.stack(sink).mean()
                reg_vals.append(float(reg.item()))
                loss = base_loss + args.var_reg * reg
            else:
                loss = base_loss
            train_scores.append(base_loss.item())
            if not loss.requires_grad:
                continue
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite water training loss")
            loss.backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in trainable):
                raise ValueError("Nonfinite water policy gradient")
            optimizer.step()
            count += 1
        cur_m = _val_metrics(
            adapter, val_graphs, model, steps=args.steps,
            val_denominators=val_denominators, step_scale_mode=args.step_scale_mode,
        )
        row = {
            "epoch": epoch,
            "validation_objective": cur_m["raw_obj"],
            "validation_norm_objective": cur_m["norm_obj"],
            "validation_feasible_count": cur_m["feas_count"],
            "validation_feasible_rate": cur_m["feas_rate"],
            "validation_max_deficit": cur_m["max_deficit"],
            "optimizer_steps": count,
            "mean_train_ratio": statistics.mean(train_scores),
        }
        if reg_vals:
            row["mean_log_var"] = statistics.mean(reg_vals)
        history.append(row)
        if _is_better_water_val(cur_m, best_m, args.selection_mode):
            best_m = cur_m
            selected_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        extra = f" log_var={row['mean_log_var']:.4f}" if reg_vals else ""
        print(
            f"epoch={epoch} feas={cur_m['feas_count']}/{len(val_graphs)} norm={cur_m['norm_obj']:.6f} "
            f"best=({best_m['feas_count']}/{len(val_graphs)}, {best_m['norm_obj']:.6f}) steps={count}{extra}",
            flush=True,
        )

    model.load_state_dict(best_state)
    model.eval()
    trows = _eval_water_items(adapter, tval_items, model, steps=args.steps, step_scale_mode=args.step_scale_mode)

    args.out_dir.mkdir(parents=True, exist_ok=False)
    ckpt = {
        "schema": SCHEMA,
        "domain": "water",
        "step_scale_mode": args.step_scale_mode,
        "selection_mode": args.selection_mode,
        "warm_start_train": False,
        "warm_start_val": False,
        "fixed_scale": args.fixed_scale,
        "feature_mode": args.feature_mode,
        "relative_head_mode": args.relative_head,
        "var_reg": args.var_reg,
        "width": args.width,
        "seed": args.seed,
        "lr": args.lr,
        "epochs": args.epochs,
        "steps": args.steps,
        "selected_epoch": selected_epoch,
        "weight_sha256": model_weights_sha256(model),
        "state_dict": best_state,
        "best_train_val_objective": best_m["raw_obj"],
        "best_train_val_norm_objective": best_m["norm_obj"],
        "best_train_val_feasible_count": best_m["feas_count"],
        "best_train_val_feasible_rate": best_m["feas_rate"],
        "history": history,
    }
    ckpt_path = args.out_dir / "policy.pt"
    torch.save(ckpt, ckpt_path)
    (args.out_dir / "transfer_val_metrics.json").write_text(
        json.dumps({
            "schema": SCHEMA, "domain": "water", "seed": args.seed,
            "step_scale_mode": args.step_scale_mode,
            "selection_mode": args.selection_mode,
            "warm_start_train": False, "warm_start_val": False, "warm_start_tval": False,
            "fixed_scale": args.fixed_scale, "feature_mode": args.feature_mode, "var_reg": args.var_reg,
            "relative_head_mode": args.relative_head,
            "selected_epoch": selected_epoch,
            "determinism": det, "checkpoint_sha256": sha256_file(ckpt_path),
            "weight_sha256": ckpt["weight_sha256"],
            "best_train_val_objective": best_m["raw_obj"],
            "best_train_val_norm_objective": best_m["norm_obj"],
            "best_train_val_feasible_count": best_m["feas_count"],
            "best_train_val_feasible_rate": best_m["feas_rate"],
            "history": history, "transfer_val": trows,
        }, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved water relative seed={args.seed} -> {args.out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("sweep-fixed", "train-relative"))
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--fixed-scale", type=float, default=1.5)
    parser.add_argument("--feature-mode", choices=("history4", "universal_dyn7"), default="universal_dyn7")
    parser.add_argument("--relative-head", choices=RELATIVE_HEAD_MODES, default="pointwise")
    parser.add_argument("--selection-mode", choices=("feas_norm", "raw"), default="feas_norm")
    parser.add_argument("--step-scale-mode", choices=STEP_SCALE_MODES, default="span")
    parser.add_argument("--var-reg", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.relative_head != "pointwise" and args.mode != "train-relative":
        parser.error("--relative-head is only used for train-relative")

    device = torch.device(args.device)
    if args.mode == "sweep-fixed":
        _mode_sweep_fixed(args, device)
    else:
        _mode_train_relative(args, device)


if __name__ == "__main__":
    main()

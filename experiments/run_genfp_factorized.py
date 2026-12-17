"""Controlled factorized response ablation: unit vs fixed global vs learned global vs frozen-global + relative head.

Strictly adheres to the frozen suite_a_fullcover (0.5 / 0.5) linear protocol:
  - Training:   192 Delaunay graphs (N in [18, 24], seed=1001, 16 scenarios)
  - Selection:  32 Delaunay graphs  (N in [18, 24], seed=2002, 16 scenarios)
  - Transfer validation (independent, frozen dense/sparse stratum, 48 graphs):
      24 dense  (12 small N in [18, 24] seed=612061 + 12 large N in [48, 52] seed=612062)
      24 sparse (exact 3N//2 spanning-tree views of the 24 dense parents, SPARSE_SEED=612063)
  - Main holdout (run ONLY if transfer validation gates pass):
      ID N20 (48), OOD N50 (24), OOD N100 (24), SNDlib-26 (26), IEEE-5 (5), Tokyo (1).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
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

import diagnose_genfp_history_scale as diag_mod
import run_genfp as runner
from src.datasets import generate_delaunay_dataset, recommended_fullcover_scenarios
from src.determinism import batch_fingerprint, enable_strict_determinism, model_weights_sha256, sha256_file
from src.genfp_factorized import (
    RELATIVE_HEAD_MODES,
    ConstantGlobalScalePolicy,
    FactorizedResponsePolicy,
    LearnedGlobalScalePolicy,
    bind_response,
)
from src.genfp_policy import terminal_objective
from src.genfp_rollout import STEP_SCALE_MODES, Backtracking, run_genfp
from src.material_cuda import cuda_material_mirror_step
from src.transport_cuda import PreparedCudaLinearFeedback
from src.transport_feedback import LinearTransportFeedback


SCHEMA = "genfp_factorized_v1"
DTYPE = torch.float64
SEEDS = (0, 1, 2, 3, 4)
FIXED_SCALE_GRID = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0)


def _source_hashes() -> dict[str, str]:
    files = (
        "material_coordinates", "transport_feedback", "material_update", "genfp_rollout",
        "genfp_policy", "genfp_history", "genfp_factorized",
        "material_cuda", "_material_cuda_kernel", "transport_cuda",
        "physics", "generalized_physarum", "datasets",
    )
    return {name: sha256_file(ROOT / "src" / f"{name}.py") for name in files}


def _run_graph(
    graph, policy, *, steps: int = 15, fast_cuda: bool = True, warm_start: bool = False,
    log_var_sink: list | None = None, step_scale_mode: str = "span",
):
    adapter = LinearTransportFeedback(gamma=0.5, lambda_fail=0.5)
    candidate_solver = None
    if fast_cuda and graph.lengths.is_cuda:
        adapter = PreparedCudaLinearFeedback(gamma=0.5, lambda_fail=0.5, batch=graph)
        candidate_solver = cuda_material_mirror_step
    shares = runner._initial(adapter, graph)
    bound = bind_response(policy, graph, log_var_sink=log_var_sink)
    return run_genfp(
        adapter, graph, shares, steps=steps, response_policy=bound,
        candidate_solver=candidate_solver, warm_start=warm_start, step_scale_mode=step_scale_mode,
    )


def _load_suite_a_train_val(device: torch.device):
    specs = runner._split_specs("linear", smoke=False, linear_task="suite_a_fullcover")
    train_batch = generate_delaunay_dataset(**specs["train"], dtype=DTYPE).to(device)
    val_batch = generate_delaunay_dataset(**specs["validation"], dtype=DTYPE).to(device)
    return train_batch, val_batch


def _load_transfer_val_items(device: torch.device):
    """Exact 48-graph independent dense (24) + sparse (24) stratified validation set."""
    items = []
    for size, lo, hi, seed in diag_mod.SPECS:
        batch = generate_delaunay_dataset(
            diag_mod.COUNT, lo, hi, regime="multicommodity_fullcover", seed=seed, dtype=DTYPE,
            num_scenarios=16 if size == "small" else recommended_fullcover_scenarios(hi),
        )
        for local, parent in enumerate(runner._graphs(batch)):
            ordinal = local + (diag_mod.COUNT if size == "large" else 0)
            for density, view in (("dense", parent), ("sparse", diag_mod.sparse_view(parent, ordinal))):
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


@torch.no_grad()
def _eval_transfer_val(items, policy, *, steps: int = 15, fast_cuda: bool = True, warm_start: bool = False, step_scale_mode: str = "span"):
    rows = []
    for item in items:
        res = _run_graph(
            item["graph"], policy, steps=steps, fast_cuda=fast_cuda,
            warm_start=warm_start, step_scale_mode=step_scale_mode,
        )
        tot = float(res.last.feedback.objective.item())
        if not math.isfinite(tot) or tot <= 0.0:
            raise ValueError(f"Invalid objective on {item['density']}/{item['size']}/{item['index']}: {tot}")
        rows.append({
            "size": item["size"],
            "density": item["density"],
            "index": item["index"],
            "nodes": item["nodes"],
            "edges": item["edges"],
            "inputs_sha256": item["inputs_sha256"],
            "total": tot,
            "initial_total": float(res.initial.feedback.objective.item()),
            "tries": [int(t.trials) for t in res.trace],
            "statuses": [t.status for t in res.trace],
            "failures": int(sum(t.failures for t in res.trace)),
            "material_residual": float(abs(res.last.shares.sum().item() - 1.0)),
        })
    return rows


@torch.no_grad()
def _val_mean(val_graphs, policy, *, steps: int = 15, fast_cuda: bool = True, step_scale_mode: str = "span"):
    return statistics.mean(
        _run_graph(g, policy, steps=steps, fast_cuda=fast_cuda, step_scale_mode=step_scale_mode).last.feedback.objective.item()
        for g in val_graphs
    )


def _train_policy(
    model, train_batch, val_batch, *, epochs: int, lr: float, steps: int, fast_cuda: bool,
    var_reg: float = 0.0, step_scale_mode: str = "span",
):
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters in policy")
    optimizer = torch.optim.Adam(trainable, lr=lr)
    train_graphs = list(runner._graphs(train_batch))
    val_graphs = list(runner._graphs(val_batch))

    with torch.no_grad():
        denominators = [
            max(1e-12, abs(_run_graph(g, None, steps=steps, fast_cuda=fast_cuda, step_scale_mode=step_scale_mode).last.feedback.objective.item()))
            for g in train_graphs
        ]
    best = _val_mean(val_graphs, model, steps=steps, fast_cuda=fast_cuda, step_scale_mode=step_scale_mode)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history = [{"epoch": 0, "validation_objective": best, "optimizer_steps": 0}]
    print(f"epoch=0 validation={best:.9g}", flush=True)

    for epoch in range(1, epochs + 1):
        count, train_scores, reg_vals = 0, [], []
        for i in torch.randperm(len(train_graphs), device="cpu").tolist():
            optimizer.zero_grad(set_to_none=True)
            sink = [] if (var_reg > 0.0 and isinstance(model, FactorizedResponsePolicy)) else None
            result = _run_graph(
                train_graphs[i], model, steps=steps, fast_cuda=fast_cuda,
                log_var_sink=sink, step_scale_mode=step_scale_mode,
            )
            base_loss = (terminal_objective(result.last) / denominators[i]).mean()
            if sink:
                reg = torch.stack(sink).mean()
                reg_vals.append(float(reg.item()))
                loss = base_loss + var_reg * reg
            else:
                loss = base_loss
            train_scores.append(base_loss.item())
            if not loss.requires_grad:
                continue
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite terminal training objective")
            loss.backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in trainable):
                raise ValueError("Nonfinite policy gradient")
            optimizer.step()
            count += 1
        val = _val_mean(val_graphs, model, steps=steps, fast_cuda=fast_cuda, step_scale_mode=step_scale_mode)
        row = {
            "epoch": epoch,
            "validation_objective": val,
            "optimizer_steps": count,
            "mean_train_ratio": statistics.mean(train_scores),
        }
        if reg_vals:
            row["mean_log_var"] = statistics.mean(reg_vals)
        history.append(row)
        if val < best:
            best = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        extra = f" log_var={row['mean_log_var']:.4f}" if reg_vals else ""
        print(f"epoch={epoch} validation={val:.9g} best={best:.9g} optimizer_steps={count}{extra}", flush=True)

    if not any(row["optimizer_steps"] for row in history):
        raise RuntimeError("No training graph produced an accepted differentiable update")
    model.load_state_dict(best_state)
    model.eval()
    return model, best_state, history, best


def _load_frozen_global(global_spec: str, device: torch.device):
    if global_spec.startswith("fixed:"):
        val = float(global_spec.split(":", 1)[1])
        return ConstantGlobalScalePolicy(val).to(device=device, dtype=DTYPE).eval(), {"kind": "fixed", "scale": val}
    if global_spec.startswith("ckpt:"):
        p = Path(global_spec.split(":", 1)[1])
        saved = torch.load(p, map_location="cpu", weights_only=True)
        if saved.get("schema") != SCHEMA or saved.get("kind") != "learned_global":
            raise ValueError(f"Expected learned_global checkpoint, got {saved.get('kind')} in {p}")
        gp = LearnedGlobalScalePolicy(width=int(saved.get("width", 32))).to(device=device, dtype=DTYPE)
        gp.load_state_dict(saved["state_dict"], strict=True)
        if model_weights_sha256(gp) != saved["weight_sha256"]:
            raise ValueError(f"Weight hash mismatch in {p}")
        gp.eval()
        return gp, {"kind": "learned_global", "checkpoint": str(p), "weight_sha256": saved["weight_sha256"], "seed": saved["seed"]}
    raise ValueError(f"Unsupported --global-spec: {global_spec}")


def _paired_stats(a: np.ndarray, b: np.ndarray, sizes: np.ndarray, *, seed: int = 612064) -> dict:
    """a, b have shape [S, G] (S seeds, G graphs)."""
    rng = np.random.default_rng(seed)
    n_boot = 10000
    S, G = a.shape
    seed_samples = rng.integers(0, S, size=(n_boot, S))
    indices = [np.flatnonzero(sizes == sz) for sz in sorted(set(sizes))]
    graph_samples = np.concatenate([rng.choice(grp, size=(n_boot, len(grp))) for grp in indices], axis=1)
    a_s = a[seed_samples[:, :, None], graph_samples[:, None, :]].mean(1)
    b_s = b[seed_samples[:, :, None], graph_samples[:, None, :]].mean(1)
    ci95 = np.quantile((100.0 * (a_s / b_s - 1.0)).mean(-1), [0.025, 0.975]).tolist()
    per_graph = 100.0 * (a.mean(0) / b.mean(0) - 1.0)
    per_seed = (100.0 * (a / b - 1.0)).mean(-1)
    return {
        "mean_rel_pct": float(per_graph.mean()),
        "median_rel_pct": float(np.median(per_graph)),
        "ci95_pct": [float(ci95[0]), float(ci95[1])],
        "graph_wins": int((per_graph < 0.0).sum()),
        "graphs": int(G),
        "p90_rel_pct": float(np.percentile(per_graph, 90)),
        "p95_rel_pct": float(np.percentile(per_graph, 95)),
        "max_rel_pct": float(per_graph.max()),
        "gt_2pct_regressions": int((per_graph > 2.0).sum()),
        "gt_5pct_regressions": int((per_graph > 5.0).sum()),
        "per_seed_mean_pct": [float(x) for x in per_seed.tolist()],
        "seed_wins": int((per_seed < 0.0).sum()),
    }


def _mode_sweep_fixed(args, device: torch.device) -> None:
    det = enable_strict_determinism(0)
    _, val_batch = _load_suite_a_train_val(device)
    val_graphs = list(runner._graphs(val_batch))
    tval_items = _load_transfer_val_items(device)

    results = {}
    best_scale, best_val = None, float("inf")
    for c in FIXED_SCALE_GRID:
        pol = None if c == 1.0 else ConstantGlobalScalePolicy(c).to(device=device, dtype=DTYPE).eval()
        val_obj = _val_mean(val_graphs, pol, steps=args.steps, fast_cuda=args.fast_cuda)
        trows = _eval_transfer_val(tval_items, pol, steps=args.steps, fast_cuda=args.fast_cuda)
        key = "unit" if c == 1.0 else f"fixed_{c:g}"
        results[key] = {
            "scale": c,
            "train_val_objective": val_obj,
            "transfer_val": trows,
            "mean_trials_dense": float(np.mean([sum(r["tries"]) for r in trows if r["density"] == "dense"])),
            "mean_trials_sparse": float(np.mean([sum(r["tries"]) for r in trows if r["density"] == "sparse"])),
        }
        if val_obj < best_val:
            best_val, best_scale = val_obj, c
        print(
            f"  [sweep c={c:3.1f}] train_val={val_obj:.6f} | "
            f"trials(dense={results[key]['mean_trials_dense']:.1f}, sparse={results[key]['mean_trials_sparse']:.1f})",
            flush=True,
        )

    # Summarize every fixed scale vs unit on dense & sparse
    unit_rows = results["unit"]["transfer_val"]
    unit_by_key = {(r["density"], r["size"], r["index"]): r["total"] for r in unit_rows}
    summary = {}
    for key, blk in results.items():
        if key == "unit":
            continue
        summary[key] = {}
        for den in ("dense", "sparse", "all"):
            sub = [r for r in blk["transfer_val"] if den == "all" or r["density"] == den]
            a = np.array([[r["total"] for r in sub]], dtype=np.float64)
            b = np.array([[unit_by_key[(r["density"], r["size"], r["index"])] for r in sub]], dtype=np.float64)
            sizes = np.array([r["size"] for r in sub])
            summary[key][den] = _paired_stats(a, b, sizes)
        print(
            f"  [vs unit {key:9s}] dense={summary[key]['dense']['mean_rel_pct']:+.3f}% (max {summary[key]['dense']['max_rel_pct']:+.2f}%) | "
            f"sparse={summary[key]['sparse']['mean_rel_pct']:+.3f}% (max {summary[key]['sparse']['max_rel_pct']:+.2f}%)",
            flush=True,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": SCHEMA,
        "mode": "sweep_fixed",
        "source_sha256": _source_hashes(),
        "determinism": det,
        "selected_on_train_val": {"scale": best_scale, "train_val_objective": best_val},
        "summary_vs_unit": summary,
        "scales": results,
    }
    out_path = args.out_dir / "fixed_scale_sweep.json"
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved fixed scale sweep -> {out_path} (best on train_val: c*={best_scale})", flush=True)


def _mode_train(args, device: torch.device, kind: str) -> None:
    det = enable_strict_determinism(args.seed)
    train_batch, val_batch = _load_suite_a_train_val(device)
    tval_items = _load_transfer_val_items(device)
    source = _source_hashes()

    global_meta = None
    if kind == "learned_global":
        model = LearnedGlobalScalePolicy(width=args.width).to(device=device, dtype=DTYPE)
    elif kind == "factorized_relative":
        if not args.global_spec:
            raise ValueError("--global-spec is required for train-relative")
        gp, global_meta = _load_frozen_global(args.global_spec, device)
        model = FactorizedResponsePolicy(
            gp, rel_width=args.width, freeze_global=True, feature_mode=args.feature_mode,
            relative_head_mode=args.relative_head,
        ).to(device=device, dtype=DTYPE)
    else:
        raise ValueError(kind)

    model, best_state, history, best_val = _train_policy(
        model, train_batch, val_batch, epochs=args.epochs, lr=args.lr, steps=args.steps,
        fast_cuda=args.fast_cuda, var_reg=args.var_reg, step_scale_mode=args.step_scale_mode,
    )
    trows = _eval_transfer_val(
        tval_items, model, steps=args.steps, fast_cuda=args.fast_cuda, step_scale_mode=args.step_scale_mode,
    )

    args.out_dir.mkdir(parents=True, exist_ok=False)
    ckpt = {
        "schema": SCHEMA,
        "kind": kind,
        "step_scale_mode": args.step_scale_mode,
        "feature_mode": args.feature_mode,
        "relative_head_mode": args.relative_head,
        "var_reg": args.var_reg,
        "width": args.width,
        "seed": args.seed,
        "lr": args.lr,
        "epochs": args.epochs,
        "steps": args.steps,
        "global_meta": global_meta,
        "source_sha256": source,
        "weight_sha256": model_weights_sha256(model),
        "state_dict": best_state,
        "best_train_val_objective": best_val,
        "history": history,
        "split_sha256": {"train": batch_fingerprint(train_batch), "validation": batch_fingerprint(val_batch)},
    }
    ckpt_path = args.out_dir / "policy.pt"
    torch.save(ckpt, ckpt_path)
    report = {
        "schema": SCHEMA,
        "kind": kind,
        "feature_mode": args.feature_mode,
        "relative_head_mode": args.relative_head,
        "var_reg": args.var_reg,
        "seed": args.seed,
        "global_meta": global_meta,
        "source_sha256": source,
        "determinism": det,
        "checkpoint_sha256": sha256_file(ckpt_path),
        "weight_sha256": ckpt["weight_sha256"],
        "best_train_val_objective": best_val,
        "history": history,
        "transfer_val": trows,
    }
    (args.out_dir / "transfer_val_metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(f"Saved {kind} seed={args.seed} -> {args.out_dir}", flush=True)


def _mode_eval_main(args, device: torch.device) -> None:
    """Evaluate a frozen factorized/global checkpoint on ALL 6 main-table suites (ID, OOD50, OOD100, SNDlib, IEEE, Tokyo)."""
    det = enable_strict_determinism(args.seed)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    kind = saved["kind"]
    if kind == "learned_global":
        model = LearnedGlobalScalePolicy(width=int(saved["width"])).to(device=device, dtype=DTYPE)
    elif kind == "factorized_relative":
        gm = saved["global_meta"]
        if gm["kind"] == "fixed":
            gp = ConstantGlobalScalePolicy(float(gm["scale"])).to(device=device, dtype=DTYPE)
        else:
            gp = LearnedGlobalScalePolicy(width=int(saved["width"])).to(device=device, dtype=DTYPE)
        model = FactorizedResponsePolicy(
            gp, rel_width=int(saved["width"]), freeze_global=True,
            feature_mode=saved.get("feature_mode", "history4"),
            relative_head_mode=saved.get("relative_head_mode", "pointwise"),
        ).to(device=device, dtype=DTYPE)
    else:
        raise ValueError(f"Unsupported checkpoint kind: {kind}")
    model.load_state_dict(saved["state_dict"], strict=True)
    assert model_weights_sha256(model) == saved["weight_sha256"]
    model.eval()

    specs = runner._split_specs("linear", smoke=False, linear_task="suite_a_fullcover")
    eval_out = {"synthetic": {}, "real": {}}
    with torch.no_grad():
        for sp in ("id", "ood50", "ood100"):
            batch = generate_delaunay_dataset(**specs[sp], dtype=DTYPE).to(device)
            rows_u, rows_m = [], []
            for g in runner._graphs(batch):
                ru = _run_graph(g, None, steps=args.steps, fast_cuda=args.fast_cuda, warm_start=args.warm_start)
                rm = _run_graph(g, model, steps=args.steps, fast_cuda=args.fast_cuda, warm_start=args.warm_start)
                rows_u.append({"total": float(ru.last.feedback.objective.item()), "tries": [int(t.trials) for t in ru.trace]})
                rows_m.append({"total": float(rm.last.feedback.objective.item()), "tries": [int(t.trials) for t in rm.trace]})
            eval_out["synthetic"][sp] = {"input_sha256": batch_fingerprint(batch), "unit": rows_u, "model": rows_m}
            print(f"  [eval-main] synthetic/{sp} done ({len(rows_m)} graphs)", flush=True)

        adapter_base = LinearTransportFeedback(gamma=0.5, lambda_fail=0.5)
        for su in ("sndlib", "ieee", "tokyo"):
            eval_out["real"][su] = {}
            for name in runner.CASES[su]:
                g, _ = runner._real_case(su, name, adapter_base, device)
                ru = _run_graph(g, None, steps=args.steps, fast_cuda=args.fast_cuda, warm_start=args.warm_start)
                rm = _run_graph(g, model, steps=args.steps, fast_cuda=args.fast_cuda, warm_start=args.warm_start)
                eval_out["real"][su][name] = {
                    "input_sha256": batch_fingerprint(g),
                    "unit": {"total": float(ru.last.feedback.objective.item()), "tries": [int(t.trials) for t in ru.trace]},
                    "model": {"total": float(rm.last.feedback.objective.item()), "tries": [int(t.trials) for t in rm.trace]},
                }
            print(f"  [eval-main] real/{su} done ({len(runner.CASES[su])} graphs)", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / f"main_eval_s{args.seed}.json"
    out_file.write_text(
        json.dumps({
            "schema": SCHEMA,
            "kind": kind,
            "relative_head_mode": saved.get("relative_head_mode", "pointwise"),
            "seed": args.seed,
            "warm_start": args.warm_start,
            "checkpoint": str(args.checkpoint),
            "weight_sha256": saved["weight_sha256"],
            "determinism": det,
            "evaluation": eval_out,
        }, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved main eval -> {out_file}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("sweep-fixed", "train-global", "train-relative", "eval-main"))
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--global-spec", type=str, default=None, help="fixed:<c> or ckpt:<path>")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--feature-mode", choices=("history4", "universal_dyn7"), default="history4")
    parser.add_argument("--relative-head", choices=RELATIVE_HEAD_MODES, default="pointwise")
    parser.add_argument("--step-scale-mode", choices=STEP_SCALE_MODES, default="span")
    parser.add_argument("--var-reg", type=float, default=0.0)
    parser.add_argument("--fast-cuda", action="store_true")
    parser.add_argument("--warm-start", action="store_true")
    args = parser.parse_args()
    if args.relative_head != "pointwise" and args.mode != "train-relative":
        parser.error("--relative-head is only used for train-relative")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    if args.mode == "sweep-fixed":
        _mode_sweep_fixed(args, device)
    elif args.mode == "train-global":
        _mode_train(args, device, "learned_global")
    elif args.mode == "train-relative":
        _mode_train(args, device, "factorized_relative")
    elif args.mode == "eval-main":
        _mode_eval_main(args, device)


if __name__ == "__main__":
    main()

"""Multi-task runner for domain-agnostic Fix_c* + UniversalDyn7 + VarReg across all Linear GenFP regimes.

Supports `suite_a_fullcover` (0.5/0.5), `suite_b_fullcover` (0.75/0.5),
`suite_gamma1_5` (1.5/0.5), and `suite_h1` (0.5/0.0) using the exact frozen splits
in `experiments/run_genfp.py` and exact frozen `Best_Known_Ref` archives in
`outputs/phase2_3_unified/phase2_3_unified_results.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_genfp_linear import SPLIT_NAMES
import run_genfp as runner
from src.datasets import generate_delaunay_dataset
from src.determinism import batch_fingerprint, enable_strict_determinism, model_weights_sha256, sha256_file
from src.genfp_factorized import RELATIVE_HEAD_MODES, ConstantGlobalScalePolicy, FactorizedResponsePolicy, bind_response
from src.genfp_policy import terminal_objective
from src.genfp_rollout import run_genfp
from src.material_cuda import cuda_material_mirror_step
from src.transport_cuda import PreparedCudaLinearFeedback
from src.transport_feedback import LinearTransportFeedback


SCHEMA = "genfp_universal_dyn7_linear_task_v1"
DTYPE = torch.float64
SCALE_GRID = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
SEEDS = (0, 1, 2, 3, 4)


def _task_params(linear_task: str) -> tuple[float, float]:
    _, gamma, lam = runner.LINEAR_TASKS[linear_task]
    return float(gamma), float(lam)


def _run_graph(
    graph, policy, *, gamma: float, lambda_fail: float, steps: int = 15,
    fast_cuda: bool = True, warm_start: bool = False, log_var_sink: list | None = None,
):
    if fast_cuda and graph.lengths.is_cuda:
        adapter = PreparedCudaLinearFeedback(gamma=gamma, lambda_fail=lambda_fail, batch=graph)
        candidate_solver = cuda_material_mirror_step
    else:
        adapter = LinearTransportFeedback(gamma=gamma, lambda_fail=lambda_fail)
        candidate_solver = None
    shares = runner._initial(adapter, graph)
    bound = bind_response(policy, graph, log_var_sink=log_var_sink)
    return run_genfp(
        adapter, graph, shares, steps=steps, response_policy=bound,
        candidate_solver=candidate_solver, warm_start=warm_start,
    )


@torch.no_grad()
def _val_mean(val_graphs, policy, *, gamma: float, lambda_fail: float, steps: int, fast_cuda: bool) -> float:
    return float(statistics.mean(
        _run_graph(g, policy, gamma=gamma, lambda_fail=lambda_fail, steps=steps, fast_cuda=fast_cuda).last.feedback.objective.item()
        for g in val_graphs
    ))


def _mode_sweep_fixed(args, device: torch.device) -> None:
    det = enable_strict_determinism(0)
    gamma, lam = _task_params(args.linear_task)
    specs = runner._split_specs("linear", smoke=False, linear_task=args.linear_task)
    val_batch = generate_delaunay_dataset(**specs["validation"], dtype=DTYPE).to(device)
    val_graphs = list(runner._graphs(val_batch))

    results = {}
    best_c, best_val = 1.0, float("inf")
    for c in SCALE_GRID:
        pol = None if c == 1.0 else ConstantGlobalScalePolicy(c).to(device=device, dtype=DTYPE).eval()
        objs, tries = [], []
        for g in val_graphs:
            res = _run_graph(g, pol, gamma=gamma, lambda_fail=lam, steps=args.steps, fast_cuda=args.fast_cuda)
            objs.append(float(res.last.feedback.objective.item()))
            tries.append(int(sum(t.trials for t in res.trace)))
        mean_obj = float(statistics.mean(objs))
        mean_tri = float(statistics.mean(tries))
        key = "unit" if c == 1.0 else f"fixed_{c:g}"
        results[key] = {"scale": c, "train_val_objective": mean_obj, "mean_trials": mean_tri}
        if mean_obj < best_val:
            best_val, best_c = mean_obj, c
        print(f"  [{args.linear_task} c={c:3.1f}] train_val={mean_obj:.9g} trials={mean_tri:.1f}", flush=True)

    u_val = results["unit"]["train_val_objective"]
    gain_max = max(0.0, u_val - best_val)
    parsimonious_c = 1.0
    # Universal parsimonious 85%-of-gain rule (if best gain is non-trivial > 1e-4 relative to unit)
    if gain_max > 1e-4 * abs(u_val):
        parsimonious_c = best_c
        for c in sorted(SCALE_GRID):
            if c < 1.0:
                continue
            k = "unit" if c == 1.0 else f"fixed_{c:g}"
            if (u_val - results[k]["train_val_objective"]) >= 0.85 * gain_max:
                parsimonious_c = c
                break

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "fixed_scale_sweep.json"
    out.write_text(json.dumps({
        "schema": SCHEMA,
        "linear_task": args.linear_task,
        "gamma": gamma,
        "lambda_fail": lam,
        "determinism": det,
        "validation_sha256": batch_fingerprint(val_batch),
        "best_scale": best_c,
        "best_val": best_val,
        "parsimonious_85pct_scale": parsimonious_c,
        "scales": results,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.linear_task} sweep -> {out} (best={best_c}, parsimonious_85pct={parsimonious_c})", flush=True)


def _mode_train_and_eval(args, device: torch.device) -> None:
    det = enable_strict_determinism(args.seed)
    gamma, lam = _task_params(args.linear_task)
    specs = runner._split_specs("linear", smoke=False, linear_task=args.linear_task)
    train_batch = generate_delaunay_dataset(**specs["train"], dtype=DTYPE).to(device)
    val_batch = generate_delaunay_dataset(**specs["validation"], dtype=DTYPE).to(device)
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
            max(1e-12, abs(_run_graph(g, None, gamma=gamma, lambda_fail=lam, steps=args.steps, fast_cuda=args.fast_cuda).last.feedback.objective.item()))
            for g in train_graphs
        ]
    best = _val_mean(val_graphs, model, gamma=gamma, lambda_fail=lam, steps=args.steps, fast_cuda=args.fast_cuda)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history = [{"epoch": 0, "validation_objective": best, "optimizer_steps": 0}]
    print(f"[{args.linear_task} s{args.seed} c={args.fixed_scale}] epoch=0 validation={best:.9g}", flush=True)

    for epoch in range(1, args.epochs + 1):
        count, train_scores, reg_vals = 0, [], []
        for i in torch.randperm(len(train_graphs), device="cpu").tolist():
            optimizer.zero_grad(set_to_none=True)
            sink = [] if args.var_reg > 0.0 else None
            res = _run_graph(
                train_graphs[i], model, gamma=gamma, lambda_fail=lam,
                steps=args.steps, fast_cuda=args.fast_cuda, log_var_sink=sink,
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
                raise ValueError("Nonfinite training objective")
            loss.backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in trainable):
                raise ValueError("Nonfinite policy gradient")
            optimizer.step()
            count += 1
        val = _val_mean(val_graphs, model, gamma=gamma, lambda_fail=lam, steps=args.steps, fast_cuda=args.fast_cuda)
        row = {
            "epoch": epoch, "validation_objective": val, "optimizer_steps": count,
            "mean_train_ratio": statistics.mean(train_scores),
        }
        if reg_vals:
            row["mean_log_var"] = statistics.mean(reg_vals)
        history.append(row)
        if val < best:
            best = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        extra = f" log_var={row['mean_log_var']:.4f}" if reg_vals else ""
        print(f"epoch={epoch} validation={val:.9g} best={best:.9g} steps={count}{extra}", flush=True)

    model.load_state_dict(best_state)
    model.eval()

    # Evaluate frozen checkpoint on all holdout splits of this task
    eval_splits = [sp for sp in ("id", "ood50", "ood100") if sp in specs]
    evaluation = {}
    with torch.no_grad():
        for sp in eval_splits:
            pool = generate_delaunay_dataset(**specs[sp], dtype=DTYPE).to(device)
            rows_u, rows_fw, rows_mc, rows_mw = [], [], [], []
            for g in runner._graphs(pool):
                ru = _run_graph(g, None, gamma=gamma, lambda_fail=lam, steps=args.steps, fast_cuda=args.fast_cuda, warm_start=False)
                rfw = _run_graph(g, gp, gamma=gamma, lambda_fail=lam, steps=args.steps, fast_cuda=args.fast_cuda, warm_start=True)
                rmc = _run_graph(g, model, gamma=gamma, lambda_fail=lam, steps=args.steps, fast_cuda=args.fast_cuda, warm_start=False)
                rmw = _run_graph(g, model, gamma=gamma, lambda_fail=lam, steps=args.steps, fast_cuda=args.fast_cuda, warm_start=True)
                rows_u.append({"total": float(ru.last.feedback.objective.item()), "trials": int(sum(t.trials for t in ru.trace))})
                rows_fw.append({"total": float(rfw.last.feedback.objective.item()), "trials": int(sum(t.trials for t in rfw.trace))})
                rows_mc.append({"total": float(rmc.last.feedback.objective.item()), "trials": int(sum(t.trials for t in rmc.trace))})
                rows_mw.append({"total": float(rmw.last.feedback.objective.item()), "trials": int(sum(t.trials for t in rmw.trace))})
            evaluation[sp] = {
                "input_sha256": batch_fingerprint(pool),
                "unit_cold": rows_u,
                "fixed_warm": rows_fw,
                "model_cold": rows_mc,
                "model_warm": rows_mw,
            }
            print(f"  [eval {args.linear_task}/{sp} s{args.seed}] done ({len(rows_mw)} graphs)", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=False)
    ckpt = {
        "schema": SCHEMA,
        "linear_task": args.linear_task,
        "gamma": gamma,
        "lambda_fail": lam,
        "fixed_scale": args.fixed_scale,
        "feature_mode": args.feature_mode,
        "relative_head_mode": args.relative_head,
        "var_reg": args.var_reg,
        "width": args.width,
        "seed": args.seed,
        "lr": args.lr,
        "epochs": args.epochs,
        "steps": args.steps,
        "weight_sha256": model_weights_sha256(model),
        "state_dict": best_state,
        "best_train_val_objective": best,
        "history": history,
        "split_sha256": {"train": batch_fingerprint(train_batch), "validation": batch_fingerprint(val_batch)},
    }
    ckpt_path = args.out_dir / "policy.pt"
    torch.save(ckpt, ckpt_path)
    (args.out_dir / "eval_metrics.json").write_text(json.dumps({
        "schema": SCHEMA,
        "linear_task": args.linear_task,
        "gamma": gamma,
        "lambda_fail": lam,
        "fixed_scale": args.fixed_scale,
        "feature_mode": args.feature_mode,
        "relative_head_mode": args.relative_head,
        "var_reg": args.var_reg,
        "seed": args.seed,
        "determinism": det,
        "checkpoint_sha256": sha256_file(ckpt_path),
        "weight_sha256": ckpt["weight_sha256"],
        "best_train_val_objective": best,
        "history": history,
        "evaluation": evaluation,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.linear_task} seed={args.seed} -> {args.out_dir}", flush=True)


def _mode_collect(args) -> None:
    arch = json.loads((args.archive_root / "phase2_3_unified" / "phase2_3_unified_results.json").read_text(encoding="utf-8"))
    reports = [json.loads((args.run_dir / f"seed{s}" / "eval_metrics.json").read_text(encoding="utf-8")) for s in SEEDS]
    task = args.linear_task
    head_mode = reports[0].get("relative_head_mode", "pointwise")
    for seed, report in zip(SEEDS, reports, strict=True):
        if (report["seed"] != seed or report["linear_task"] != task
                or report.get("relative_head_mode", "pointwise") != head_mode):
            raise ValueError("Seed, task or relative response head mismatch")
    splits = list(reports[0]["evaluation"].keys())
    summary = {}

    print(f"\n=== {task} (gamma={reports[0]['gamma']}, lambda={reports[0]['lambda_fail']}, fixed_c={reports[0]['fixed_scale']}) ===")
    print(f"{'Split':8s} | {'Unit':>9s} | {'Fix_W':>9s} | {'Dyn7_C':>9s} | {'Dyn7_W':>9s} | {'NP-TI':>9s} | {'L2O':>9s} | {'Trials(U/FW/MW)':>18s}")
    for sp in splits:
        arch_label = SPLIT_NAMES[sp]
        methods = arch["synthetic"][task][arch_label]["methods"]
        ref = np.asarray(methods["Best_Known_Ref"]["per_graph_mean_total"], dtype=np.float64)
        u_tot = np.asarray([r["total"] for r in reports[0]["evaluation"][sp]["unit_cold"]], dtype=np.float64)
        fw_tot = np.asarray([r["total"] for r in reports[0]["evaluation"][sp]["fixed_warm"]], dtype=np.float64)
        mc_tot = np.asarray([[r["total"] for r in rep["evaluation"][sp]["model_cold"]] for rep in reports], dtype=np.float64)
        mw_tot = np.asarray([[r["total"] for r in rep["evaluation"][sp]["model_warm"]] for rep in reports], dtype=np.float64)

        g_u = float((100.0 * (u_tot / ref - 1.0)).mean())
        g_fw = float((100.0 * (fw_tot / ref - 1.0)).mean())
        g_mc_seeds = 100.0 * (mc_tot / ref[None, :] - 1.0).mean(axis=1)
        g_mw_seeds = 100.0 * (mw_tot / ref[None, :] - 1.0).mean(axis=1)
        def _arch_gap(mname: str) -> float:
            v = methods[mname]["gap_vs_ref_pct"]
            return float(v["mean"] if isinstance(v, dict) else v)

        npti = _arch_gap("NeuralPhysarum_TransferImpedance")
        l2o = _arch_gap("LearnedMirrorDescent_L2O")
        tri_u = float(np.mean([r["trials"] for r in reports[0]["evaluation"][sp]["unit_cold"]]))
        tri_fw = float(np.mean([r["trials"] for r in reports[0]["evaluation"][sp]["fixed_warm"]]))
        tri_mw = float(np.mean([r["trials"] for rep in reports for r in rep["evaluation"][sp]["model_warm"]]))

        summary[sp] = {
            "graphs": int(len(ref)),
            "unit": g_u,
            "fixed_warm": g_fw,
            "dyn7_cold": float(g_mc_seeds.mean()),
            "dyn7_warm": float(g_mw_seeds.mean()),
            "dyn7_warm_per_seed": g_mw_seeds.tolist(),
            "legacy_np": npti,
            "LearnedMirrorDescent_L2O": l2o,
            "FSNet_2025_15": _arch_gap("FSNet_2025_15"),
            "GraphGPS_RRWP": _arch_gap("GraphGPS_RRWP"),
            "mean_trials": {"unit_cold": tri_u, "fixed_warm": tri_fw, "dyn7_warm": tri_mw},
        }
        print(
            f"{sp:8s} | {g_u:9.5f} | {g_fw:9.5f} | {g_mc_seeds.mean():9.5f} | {g_mw_seeds.mean():9.5f} | "
            f"{npti:9.5f} | {l2o:9.5f} | {tri_u:5.1f}/{tri_fw:5.1f}/{tri_mw:5.1f}"
        )
        print(f"         per-seed warm: {[round(x, 4) for x in g_mw_seeds.tolist()]}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if head_mode == "pointwise" else f"_{head_mode.upper()}"
    out = args.out_dir / f"GENFP_UNIVERSAL_DYN7_{task.upper()}{suffix}_2026-12-06.json"
    out.write_text(json.dumps({
        "schema": SCHEMA,
        "linear_task": task,
        "gamma": reports[0]["gamma"],
        "lambda_fail": reports[0]["lambda_fail"],
        "fixed_scale": reports[0]["fixed_scale"],
        "feature_mode": reports[0]["feature_mode"],
        "relative_head_mode": head_mode,
        "var_reg": reports[0]["var_reg"],
        "weights": {str(r["seed"]): r["weight_sha256"] for r in reports},
        "summary": summary,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved summary -> {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("sweep-fixed", "train-and-eval", "collect"))
    parser.add_argument("--linear-task", required=True, choices=tuple(runner.LINEAR_TASKS.keys()))
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--archive-root", type=Path, default=Path("outputs"))
    parser.add_argument("--fixed-scale", type=float, default=1.5)
    parser.add_argument("--feature-mode", choices=("history4", "universal_dyn7"), default="universal_dyn7")
    parser.add_argument("--relative-head", choices=RELATIVE_HEAD_MODES, default="pointwise")
    parser.add_argument("--var-reg", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fast-cuda", action="store_true")
    args = parser.parse_args()
    if args.relative_head != "pointwise" and args.mode != "train-and-eval":
        parser.error("--relative-head is only used for train-and-eval")

    if args.mode == "collect":
        _mode_collect(args)
        return
    device = torch.device(args.device)
    if args.mode == "sweep-fixed":
        _mode_sweep_fixed(args, device)
    else:
        _mode_train_and_eval(args, device)


if __name__ == "__main__":
    main()

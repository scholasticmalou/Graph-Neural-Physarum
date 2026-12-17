"""Independent same-budget protocol for Exchange-Law GenFP (Suite A 0.5/0.5, 15 steps).

Protocol is intentionally separated from multiplier-based factorized GenFP (`run_genfp_factorized.py`),
while reusing the exact same:
  - Suite A 0.5/0.5 192/32 synthetic splits (`split_sha256` verified),
  - 48-graph independent dense (24) / sparse (24) transfer validation (`inputs_sha256` verified),
  - 15-step budget, Armijo backtracking, and physical recomputation verification,
  - seeds 0-4, lr=0.003, var_reg=0.02, width=32.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze_genfp_factorized as ana
import run_genfp as runner
import run_genfp_factorized as fac
from src.datasets import generate_delaunay_dataset
from src.determinism import batch_fingerprint, enable_strict_determinism, model_weights_sha256, sha256_file
from src.genfp_exchange import PARTICIPATION_NORM_MODES, ExchangeStrengthGNN, run_exchange_genfp
from src.genfp_policy import terminal_objective
from src.genfp_rollout import STEP_SCALE_MODES
from src.transport_cuda import PreparedCudaLinearFeedback
from src.transport_feedback import LinearTransportFeedback


SCHEMA = "genfp_exchange_v1"
DTYPE = torch.float64
ALPHA0_GRID = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)


def _source_hashes() -> dict[str, str]:
    files = (
        "material_coordinates", "transport_feedback", "genfp_rollout",
        "genfp_policy", "genfp_factorized", "genfp_exchange",
        "transport_cuda", "physics", "datasets",
    )
    return {name: sha256_file(ROOT / "src" / f"{name}.py") for name in files}


def _run_exchange_graph(
    graph,
    model: ExchangeStrengthGNN | None,
    *,
    alpha_0: float = 1.5,
    steps: int = 15,
    fast_cuda: bool = True,
    warm_start: bool = False,
    log_var_sink: list | None = None,
    step_scale_mode: str = "span",
):
    adapter = LinearTransportFeedback(gamma=0.5, lambda_fail=0.5)
    if fast_cuda and graph.lengths.is_cuda:
        adapter = PreparedCudaLinearFeedback(gamma=0.5, lambda_fail=0.5, batch=graph)
    shares = runner._initial(adapter, graph)
    bound = None if model is None else model.bind_rollout(graph, log_var_sink=log_var_sink)
    return run_exchange_genfp(
        adapter,
        graph,
        shares,
        steps=steps,
        exchange_policy=bound,
        alpha_0=alpha_0 if model is None else model.alpha_0,
        warm_start=warm_start,
        step_scale_mode=step_scale_mode,
    )


@torch.no_grad()
def _eval_transfer_val(items, model, *, alpha_0: float, steps: int, fast_cuda: bool, warm_start: bool = False, step_scale_mode: str = "span"):
    rows = []
    for item in items:
        res = _run_exchange_graph(
            item["graph"], model, alpha_0=alpha_0, steps=steps, fast_cuda=fast_cuda,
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
def _val_mean(val_graphs, model, *, alpha_0: float, steps: int, fast_cuda: bool, step_scale_mode: str = "span") -> float:
    return statistics.mean(
        _run_exchange_graph(g, model, alpha_0=alpha_0, steps=steps, fast_cuda=fast_cuda, step_scale_mode=step_scale_mode).last.feedback.objective.item()
        for g in val_graphs
    )


def _mode_sweep_ref(args, device: torch.device) -> None:
    det = enable_strict_determinism(0)
    _, val_batch = fac._load_suite_a_train_val(device)
    val_graphs = list(runner._graphs(val_batch))
    tval_items = fac._load_transfer_val_items(device)

    results = {}
    best_alpha, best_val = None, float("inf")
    for a0 in ALPHA0_GRID:
        val_obj = _val_mean(val_graphs, None, alpha_0=a0, steps=args.steps, fast_cuda=args.fast_cuda)
        trows = _eval_transfer_val(tval_items, None, alpha_0=a0, steps=args.steps, fast_cuda=args.fast_cuda)
        key = f"exchange_ref_{a0:g}"
        results[key] = {
            "alpha_0": a0,
            "train_val_objective": val_obj,
            "transfer_val": trows,
            "mean_trials_dense": float(statistics.mean(sum(r["tries"]) for r in trows if r["density"] == "dense")),
            "mean_trials_sparse": float(statistics.mean(sum(r["tries"]) for r in trows if r["density"] == "sparse")),
        }
        if val_obj < best_val:
            best_val, best_alpha = val_obj, a0
        print(
            f"  [exchange-ref alpha_0={a0:3.1f}] train_val={val_obj:.6f} | "
            f"trials(dense={results[key]['mean_trials_dense']:.1f}, sparse={results[key]['mean_trials_sparse']:.1f})",
            flush=True,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "exchange_ref_sweep.json"
    out_path.write_text(
        json.dumps({
            "schema": SCHEMA,
            "mode": "sweep_ref",
            "source_sha256": _source_hashes(),
            "determinism": det,
            "selected_on_train_val": {"alpha_0": best_alpha, "train_val_objective": best_val},
            "scales": results,
        }, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved Exchange-Ref sweep -> {out_path} (best alpha_0*={best_alpha})", flush=True)


def _mode_train(args, device: torch.device) -> None:
    det = enable_strict_determinism(args.seed)
    train_batch, val_batch = fac._load_suite_a_train_val(device)
    tval_items = fac._load_transfer_val_items(device)
    source = _source_hashes()

    model = ExchangeStrengthGNN(
        width=args.width,
        alpha_0=args.alpha0,
        kappa=args.kappa,
        use_node_participation=args.use_node_participation,
        node_log_bound=args.node_log_bound,
        max_local_log=args.max_local_log,
        participation_norm=args.participation_norm,
    ).to(device=device, dtype=DTYPE)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=args.lr)
    train_graphs = list(runner._graphs(train_batch))
    val_graphs = list(runner._graphs(val_batch))

    with torch.no_grad():
        denominators = [
            max(
                1e-12,
                abs(_run_exchange_graph(g, None, alpha_0=args.alpha0, steps=args.steps, fast_cuda=args.fast_cuda, step_scale_mode=args.step_scale_mode).last.feedback.objective.item()),
            )
            for g in train_graphs
        ]

    best = _val_mean(val_graphs, model, alpha_0=args.alpha0, steps=args.steps, fast_cuda=args.fast_cuda, step_scale_mode=args.step_scale_mode)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history = [{"epoch": 0, "validation_objective": best, "optimizer_steps": 0}]
    print(f"epoch=0 validation={best:.9g}", flush=True)

    for epoch in range(1, args.epochs + 1):
        count, train_scores, reg_vals = 0, [], []
        for i in torch.randperm(len(train_graphs), device="cpu").tolist():
            optimizer.zero_grad(set_to_none=True)
            sink = [] if args.var_reg > 0.0 else None
            res = _run_exchange_graph(
                train_graphs[i], model, alpha_0=args.alpha0, steps=args.steps,
                fast_cuda=args.fast_cuda, log_var_sink=sink, step_scale_mode=args.step_scale_mode,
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
                raise ValueError("Nonfinite terminal training objective")
            loss.backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in trainable):
                raise ValueError("Nonfinite policy gradient")
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=5.0)
            optimizer.step()
            count += 1
        val = _val_mean(val_graphs, model, alpha_0=args.alpha0, steps=args.steps, fast_cuda=args.fast_cuda, step_scale_mode=args.step_scale_mode)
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

    model.load_state_dict(best_state)
    model.eval()
    trows = _eval_transfer_val(
        tval_items, model, alpha_0=args.alpha0, steps=args.steps,
        fast_cuda=args.fast_cuda, step_scale_mode=args.step_scale_mode,
    )

    args.out_dir.mkdir(parents=True, exist_ok=False)
    ckpt = {
        "schema": SCHEMA,
        "kind": "exchange_strength_gnn",
        "step_scale_mode": args.step_scale_mode,
        "participation_norm": args.participation_norm,
        "width": args.width,
        "alpha_0": args.alpha0,
        "kappa": args.kappa,
        "use_node_participation": args.use_node_participation,
        "node_log_bound": args.node_log_bound,
        "max_local_log": args.max_local_log,
        "var_reg": args.var_reg,
        "seed": args.seed,
        "lr": args.lr,
        "epochs": args.epochs,
        "steps": args.steps,
        "source_sha256": source,
        "weight_sha256": model_weights_sha256(model),
        "state_dict": best_state,
        "best_train_val_objective": best,
        "history": history,
        "split_sha256": {"train": batch_fingerprint(train_batch), "validation": batch_fingerprint(val_batch)},
    }
    ckpt_path = args.out_dir / "policy.pt"
    torch.save(ckpt, ckpt_path)
    report = {
        "schema": SCHEMA,
        "kind": "exchange_strength_gnn",
        "step_scale_mode": args.step_scale_mode,
        "participation_norm": args.participation_norm,
        "alpha_0": args.alpha0,
        "kappa": args.kappa,
        "use_node_participation": args.use_node_participation,
        "node_log_bound": args.node_log_bound,
        "max_local_log": args.max_local_log,
        "var_reg": args.var_reg,
        "seed": args.seed,
        "source_sha256": source,
        "determinism": det,
        "checkpoint_sha256": sha256_file(ckpt_path),
        "weight_sha256": ckpt["weight_sha256"],
        "best_train_val_objective": best,
        "history": history,
        "transfer_val": trows,
    }
    (args.out_dir / "transfer_val_metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(f"Saved ExchangeStrengthGNN seed={args.seed} -> {args.out_dir}", flush=True)


def _mode_eval_main(args, device: torch.device) -> None:
    det = enable_strict_determinism(args.seed)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = ExchangeStrengthGNN(
        width=int(saved["width"]),
        alpha_0=float(saved["alpha_0"]),
        kappa=float(saved["kappa"]),
        use_node_participation=bool(saved.get("use_node_participation", False)),
        node_log_bound=float(saved.get("node_log_bound", 0.5)),
        max_local_log=saved.get("max_local_log", None),
        participation_norm=str(saved.get("participation_norm", "unweighted")),
    ).to(device=device, dtype=DTYPE)
    model.load_state_dict(saved["state_dict"], strict=True)
    assert model_weights_sha256(model) == saved["weight_sha256"]
    model.eval()

    specs = runner._split_specs("linear", smoke=False, linear_task="suite_a_fullcover")
    eval_out = {"synthetic": {}, "real": {}}
    with torch.no_grad():
        for sp in ("id", "ood50", "ood100"):
            batch = generate_delaunay_dataset(**specs[sp], dtype=DTYPE).to(device)
            rows_ref, rows_m = [], []
            for g in runner._graphs(batch):
                rr = _run_exchange_graph(
                    g, None, alpha_0=model.alpha_0, steps=args.steps,
                    fast_cuda=args.fast_cuda, warm_start=args.warm_start,
                )
                rm = _run_exchange_graph(
                    g, model, alpha_0=model.alpha_0, steps=args.steps,
                    fast_cuda=args.fast_cuda, warm_start=args.warm_start,
                )
                rows_ref.append({"total": float(rr.last.feedback.objective.item()), "tries": [int(t.trials) for t in rr.trace]})
                rows_m.append({"total": float(rm.last.feedback.objective.item()), "tries": [int(t.trials) for t in rm.trace]})
            eval_out["synthetic"][sp] = {"input_sha256": batch_fingerprint(batch), "exchange_ref": rows_ref, "model": rows_m}
            print(f"  [eval-main] synthetic/{sp} done ({len(rows_m)} graphs)", flush=True)

        adapter_base = LinearTransportFeedback(gamma=0.5, lambda_fail=0.5)
        for su in ("sndlib", "ieee", "tokyo"):
            eval_out["real"][su] = {}
            for name in runner.CASES[su]:
                g, _ = runner._real_case(su, name, adapter_base, device)
                rr = _run_exchange_graph(
                    g, None, alpha_0=model.alpha_0, steps=args.steps,
                    fast_cuda=args.fast_cuda, warm_start=args.warm_start,
                )
                rm = _run_exchange_graph(
                    g, model, alpha_0=model.alpha_0, steps=args.steps,
                    fast_cuda=args.fast_cuda, warm_start=args.warm_start,
                )
                eval_out["real"][su][name] = {
                    "input_sha256": batch_fingerprint(g),
                    "exchange_ref": {"total": float(rr.last.feedback.objective.item()), "tries": [int(t.trials) for t in rr.trace]},
                    "model": {"total": float(rm.last.feedback.objective.item()), "tries": [int(t.trials) for t in rm.trace]},
                }
            print(f"  [eval-main] real/{su} done ({len(runner.CASES[su])} graphs)", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / f"main_eval_s{args.seed}.json"
    out_file.write_text(
        json.dumps({
            "schema": SCHEMA,
            "kind": "exchange_strength_gnn",
            "alpha_0": model.alpha_0,
            "kappa": model.kappa,
            "seed": args.seed,
            "warm_start": args.warm_start,
            "checkpoint": str(args.checkpoint),
            "weight_sha256": saved["weight_sha256"],
            "determinism": det,
            "evaluation": eval_out,
        }, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved exchange main eval -> {out_file}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("sweep-ref", "train", "eval-main"))
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--alpha0", type=float, default=1.5)
    parser.add_argument("--kappa", type=float, default=2.0)
    parser.add_argument("--use-node-participation", action="store_true")
    parser.add_argument("--node-log-bound", type=float, default=0.5)
    parser.add_argument("--max-local-log", type=float, default=None)
    parser.add_argument("--participation-norm", choices=PARTICIPATION_NORM_MODES, default="unweighted")
    parser.add_argument("--step-scale-mode", choices=STEP_SCALE_MODES, default="span")
    parser.add_argument("--var-reg", type=float, default=0.02)
    parser.add_argument("--fast-cuda", action="store_true")
    parser.add_argument("--warm-start", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    if args.mode == "sweep-ref":
        _mode_sweep_ref(args, device)
    elif args.mode == "train":
        _mode_train(args, device)
    elif args.mode == "eval-main":
        _mode_eval_main(args, device)


if __name__ == "__main__":
    main()

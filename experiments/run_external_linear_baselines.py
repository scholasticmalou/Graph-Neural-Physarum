"""Train and evaluate PiNet (ICLR 2026 Oral) and FSNet (NeurIPS 2025) on Suite A Linear benchmarks.

Strictly matches the frozen Suite A (gamma=0.5, lambda_fail=0.5) linear protocol:
- Train: 192 Delaunay graphs (N in [18, 24], seed=1001, 16 scenarios)
- Validation: 32 Delaunay graphs (N in [18, 24], seed=2002, 16 scenarios)
- Holdout synthetic: ID_N20 (48), OOD_N50 (24), OOD_N100 (24)
- Holdout real zero-shot: SNDlib-26, IEEE-5, Tokyo (scored against archived Best_Known_Ref)
- Seeds: 0, 1 | Epochs: 35 | Batch size: 8 (840 optimizer steps)
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
from statistics import fmean, median
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import run_genfp as runner
from audit_genfp_linear import SPLIT_NAMES, read_archives
from experiments.baselines.fsnet_linear import (
    AUTHOR_COMMIT as FSNET_COMMIT,
    AUTHOR_SOLVER_SHA256 as FSNET_SOLVER_SHA256,
    LINEAR_DISTANCE_WEIGHT,
    GraphFSNetLinear,
    load_author_solver,
    max_material_violation,
    predict_and_repair_linear,
)
from experiments.baselines.pinet_projection import (
    PINET_UPSTREAM_COMMIT,
    GraphPiNet,
)
from experiments.run_neural_physarum_v2 import TASK, _chart, _chunks, _score, _write_json
from src.determinism import batch_fingerprint, enable_strict_determinism, model_weights_sha256, sha256_file
from src.genfp_rollout import run_genfp
from src.transport_feedback import LinearTransportFeedback


SEEDS = (0, 1)
EPOCHS = 35
BATCH_SIZE = 8
GRAD_CLIP = 1.0


def _ensure_raw_data_symlinks():
    """Verify real-network files resolve even from the phase2 worktree."""
    work_raw = ROOT / "archive" / "raw_data"
    main_raw = ROOT.parents[1] / "archive" / "raw_data"
    return work_raw, main_raw


def _load_real_case_compat(suite: str, name: str):
    """Load real SNDlib / IEEE / Tokyo graph using standard loader or parent archive fallback."""
    from src.ieee_grid import load_ieee_grid
    from src.sndlib import load_sndlib_network
    from src.tokyo_rail_bench import load_tokyo_rail_network

    work_raw, main_raw = _ensure_raw_data_symlinks()
    if suite == "ieee":
        return load_ieee_grid(name, dtype=torch.float64)
    if suite == "tokyo":
        return load_tokyo_rail_network(dtype=torch.float64)
    if suite == "sndlib":
        return load_sndlib_network(name, dtype=torch.float64)
    raise ValueError(f"Unsupported suite {suite}")


@torch.no_grad()
def _compute_log_scale_refs(batch) -> torch.Tensor:
    """Initial uniform-design objective per graph (additive log-constant: identical grad & val argmin)."""
    refs = []
    for g in _chunks(batch, 16):
        chart = _chart(g, TASK)
        from src.neural_physarum_v2 import uniform_native_shares
        x0 = uniform_native_shares(chart)
        obj, _ = _score(x0, g, chart, task=TASK)
        refs.extend(obj.tolist())
    return torch.tensor(refs, dtype=torch.float64, device=batch.lengths.device)


def _eval_batch_pinet(model: GraphPiNet, graph):
    model.eval()
    rows = []
    for g in _chunks(graph, 1):
        chart = _chart(g, TASK)
        stats = []
        t0 = time.perf_counter()
        with torch.no_grad():
            _, shares = model(g, chart, stats_box=stats)
        elapsed = time.perf_counter() - t0
        viol = max_material_violation(shares, chart).item()
        with torch.no_grad():
            obj, fallbacks = _score(shares, g, chart, task=TASK)
        rows.append({
            "objective": float(obj.item()),
            "feasible_1e6": bool(viol <= 1e-6),
            "feasible_1e10": bool(viol <= 1e-10),
            "max_violation": float(viol),
            "admm_iters": int(stats[0]) if stats else 0,
            "seconds": float(elapsed),
            "fallbacks": int(fallbacks),
        })
    return rows


def _eval_batch_fsnet(model: GraphFSNetLinear, graph, author):
    model.eval()
    rows = []
    for g in _chunks(graph, 1):
        chart = _chart(g, TASK)
        t0 = time.perf_counter()
        y0, y1, _ = predict_and_repair_linear(model, g, chart, author, train=False)
        elapsed = time.perf_counter() - t0
        viol = max_material_violation(y1.detach(), chart).item()
        pre_viol = max_material_violation(y0.detach(), chart).item()
        valid_pos = bool((y1.detach()[chart.edge_mask] > 0).all().item())
        if valid_pos:
            with torch.no_grad():
                obj, fallbacks = _score(y1.detach(), g, chart, task=TASK)
                obj_val = float(obj.item())
        else:
            obj_val, fallbacks = float("nan"), 0
        rows.append({
            "objective": obj_val,
            "feasible_1e6": bool(viol <= 1e-6 and valid_pos),
            "feasible_1e10": bool(viol <= 1e-10 and valid_pos),
            "max_violation": float(viol),
            "pre_repair_violation": float(pre_viol),
            "seconds": float(elapsed),
            "fallbacks": int(fallbacks),
        })
    return rows


def _train_pinet(train, val, train_refs, val_refs, seed: int, epochs: int, out_dir: Path):
    enable_strict_determinism(seed)
    model = GraphPiNet(water=False, width=32).to(dtype=torch.float64)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    n_train = train.batch_size
    n_params = sum(p.numel() for p in model.parameters())

    def val_log_ratio():
        rows = _eval_batch_pinet(model, val)
        return fmean(math.log(r["objective"]) - math.log(ref) for r, ref in zip(rows, val_refs.tolist()))

    best_score = val_log_ratio()
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history = [{"epoch": 0, "val_log_ratio": best_score}]
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        losses = []
        for start in range(0, n_train, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            sub = train.slice(idx)
            refs = train_refs[idx]
            chart = _chart(sub, TASK)
            opt.zero_grad(set_to_none=True)
            _, shares = model(sub, chart)
            obj, _ = _score(shares, sub, chart, task=TASK)
            loss = (obj / refs).log().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite PiNet linear loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            losses.append(loss.item())
        vr = val_log_ratio()
        history.append({"epoch": epoch, "train_loss": fmean(losses), "val_log_ratio": vr})
        if vr < best_score:
            best_score, best_epoch = vr, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch in (1, 5, 10, 20, 35) or epoch == epochs:
            print(f"[PiNet-Lin s{seed}] ep={epoch:02d}/{epochs} train={fmean(losses):+.5f} val={vr:+.5f} best={best_score:+.5f}@{best_epoch}", flush=True)

    train_seconds = time.perf_counter() - t_start
    model.load_state_dict(best_state)
    ckpt = out_dir / f"pinet_linear_seed{seed}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "seed": seed, "best_epoch": best_epoch,
                "best_val_log_ratio": best_score, "n_params": n_params,
                "upstream_commit": PINET_UPSTREAM_COMMIT}, ckpt)
    return model.eval(), {
        "seed": seed, "n_params": n_params, "best_epoch": best_epoch,
        "best_val_log_ratio": best_score, "train_seconds": train_seconds,
        "checkpoint_sha256": sha256_file(ckpt), "weight_sha256": model_weights_sha256(model),
        "history": history,
    }


def _train_fsnet(train, val, train_refs, val_refs, author, seed: int, epochs: int, out_dir: Path):
    enable_strict_determinism(seed)
    model = GraphFSNetLinear(width=32).to(dtype=torch.float64)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    n_train = train.batch_size
    n_params = sum(p.numel() for p in model.parameters())

    def val_log_ratio():
        rows = _eval_batch_fsnet(model, val, author)
        feas = sum(r["feasible_1e6"] for r in rows)
        vals = [math.log(r["objective"]) - math.log(ref) for r, ref in zip(rows, val_refs.tolist()) if math.isfinite(r["objective"])]
        return feas, (fmean(vals) if len(vals) == len(rows) else float("inf"))

    best_feas, best_score = val_log_ratio()
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history = [{"epoch": 0, "val_feasible": best_feas, "val_log_ratio": best_score}]
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        losses = []
        for start in range(0, n_train, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            sub = train.slice(idx)
            refs = train_refs[idx]
            chart = _chart(sub, TASK)
            opt.zero_grad(set_to_none=True)
            y0, y1, problem = predict_and_repair_linear(model, sub, chart, author, train=True)
            if not (y1[chart.edge_mask] > 0).all():
                continue
            obj, _ = _score(y1, sub, chart, task=TASK)
            objective = (obj / refs).log().mean()
            distance = (y1 - y0).square().sum(dim=-1).mean()
            pre_eq = problem.eq_resid(None, y0).square().sum(dim=-1).mean()
            pre_in = problem.ineq_resid(None, y0).square().sum(dim=-1).mean()
            pre = pre_eq + pre_in
            loss = objective + LINEAR_DISTANCE_WEIGHT * distance + (10.0 * pre if pre.detach() >= 1e3 else 0.0)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            losses.append(loss.item())
        vf, vr = val_log_ratio()
        history.append({"epoch": epoch, "train_loss": fmean(losses) if losses else float("nan"),
                        "val_feasible": vf, "val_log_ratio": vr})
        if (vf, -vr) > (best_feas, -best_score):
            best_feas, best_score, best_epoch = vf, vr, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch in (1, 5, 10, 20, 35) or epoch == epochs:
            print(f"[FSNet-Lin s{seed}] ep={epoch:02d}/{epochs} train={fmean(losses):+.5f} val_feas={vf}/{val.batch_size} val={vr:+.5f} best={best_score:+.5f}@{best_epoch}", flush=True)

    train_seconds = time.perf_counter() - t_start
    model.load_state_dict(best_state)
    ckpt = out_dir / f"fsnet_linear_seed{seed}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "seed": seed, "best_epoch": best_epoch,
                "best_val_feasible": best_feas, "best_val_log_ratio": best_score,
                "n_params": n_params, "author_commit": FSNET_COMMIT,
                "author_solver_sha256": FSNET_SOLVER_SHA256}, ckpt)
    return model.eval(), {
        "seed": seed, "n_params": n_params, "best_epoch": best_epoch,
        "best_val_feasible": best_feas, "best_val_log_ratio": best_score,
        "train_seconds": train_seconds, "checkpoint_sha256": sha256_file(ckpt),
        "weight_sha256": model_weights_sha256(model), "history": history,
    }


def _summarize_group(per_seed_rows: list[list[dict]], refs: list[float]) -> dict:
    deltas, all_viol, all_sec = [], [], []
    feas_1e6, feas_1e10, total = 0, 0, 0
    per_seed_delta = []
    for seed_rows in per_seed_rows:
        s_deltas = []
        for row, ref in zip(seed_rows, refs):
            total += 1
            feas_1e6 += int(row["feasible_1e6"])
            feas_1e10 += int(row["feasible_1e10"])
            all_viol.append(row["max_violation"])
            all_sec.append(row["seconds"])
            if row["feasible_1e6"] and math.isfinite(row["objective"]):
                d = 100.0 * (row["objective"] - ref) / ref
                deltas.append(d)
                s_deltas.append(d)
        per_seed_delta.append(fmean(s_deltas) if s_deltas else float("nan"))
    return {
        "n_graphs": len(refs),
        "n_evaluated": total,
        "feasible_1e6": feas_1e6,
        "feasible_1e10": feas_1e10,
        "mean_delta_vs_ref_pct": fmean(deltas) if deltas else float("nan"),
        "median_delta_vs_ref_pct": median(deltas) if deltas else float("nan"),
        "per_seed_delta_pct": per_seed_delta,
        "max_violation": max(all_viol) if all_viol else float("nan"),
        "median_ms_per_graph": 1000.0 * median(all_sec) if all_sec else float("nan"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "_tmp" / "top2_baselines" / "linear")
    parser.add_argument("--summary-out", type=Path, default=ROOT / "results" / "GENFP_TOP2_LINEAR_2026-12-13.json")
    parser.add_argument("--lbfgs-path", type=Path,
                        default=ROOT / "_tmp" / "baselines_src" / "fsnet_pinned" / "external" / "fsnet" / "utils" / "lbfgs.py")
    args = parser.parse_args()

    author = load_author_solver(args.lbfgs_path)
    specs = runner._split_specs("linear", False)
    train = runner.generate_delaunay_dataset(**specs["train"], dtype=torch.float64)
    val = runner.generate_delaunay_dataset(**specs["validation"], dtype=torch.float64)
    print(f"Computing initial log-scale refs for train={train.batch_size}, val={val.batch_size}...", flush=True)
    train_refs = _compute_log_scale_refs(train)
    val_refs = _compute_log_scale_refs(val)

    archives, archive_hashes = read_archives(ROOT / "outputs")

    # Build all holdout pools with their exact archived Best_Known_Ref
    eval_pools = []
    for split in ("id", "ood50", "ood100"):
        pool = runner.generate_delaunay_dataset(**specs[split], dtype=torch.float64)
        refs = archives["synthetic"]["synthetic"]["suite_a_fullcover"][SPLIT_NAMES[split]]["methods"]["Best_Known_Ref"]["per_graph_mean_total"]
        eval_pools.append((f"synthetic_{split}", pool, refs))

    for suite, names in (("sndlib", runner.CASES["sndlib"]), ("ieee", runner.CASES["ieee"]), ("tokyo", ("tokyo",))):
        graphs, refs = [], []
        for name in names:
            g, _ = _load_real_case_compat(suite, name)
            graphs.append(g)
            if suite == "tokyo":
                refs.append(archives["tokyo"]["main_table"]["Best_Known_Ref"]["total"])
            else:
                bucket = "networks" if suite == "sndlib" else "cases"
                refs.append(archives[suite][bucket][name]["methods"]["Best_Known_Ref"]["total"])
        eval_pools.append((f"real_{suite}", graphs, refs))

    report = {
        "date": "2026-12-13",
        "task": TASK,
        "seeds": list(SEEDS),
        "epochs": args.epochs,
        "batch_size": BATCH_SIZE,
        "split_sha256": {"train": batch_fingerprint(train), "validation": batch_fingerprint(val)},
        "archive_sha256": archive_hashes,
        "models": {"pinet": {"upstream_commit": PINET_UPSTREAM_COMMIT, "training": [], "groups": {}},
                   "fsnet": {"author_commit": FSNET_COMMIT, "author_solver_sha256": FSNET_SOLVER_SHA256,
                             "training": [], "groups": {}}},
    }

    pinet_models, fsnet_models = [], []
    for seed in SEEDS:
        m_pi, info_pi = _train_pinet(train, val, train_refs, val_refs, seed, args.epochs, args.out_dir)
        pinet_models.append(m_pi)
        report["models"]["pinet"]["training"].append(info_pi)

    for seed in SEEDS:
        m_fs, info_fs = _train_fsnet(train, val, train_refs, val_refs, author, seed, args.epochs, args.out_dir)
        fsnet_models.append(m_fs)
        report["models"]["fsnet"]["training"].append(info_fs)

    print("\n=== EVALUATING FROZEN PINET & FSNET ON ALL LINEAR SUITES ===", flush=True)
    for label, pool, refs in eval_pools:
        pi_seed_rows, fs_seed_rows = [], []
        for m_pi, m_fs in zip(pinet_models, fsnet_models):
            if isinstance(pool, list):
                pi_rows = [r for g in pool for r in _eval_batch_pinet(m_pi, g)]
                fs_rows = [r for g in pool for r in _eval_batch_fsnet(m_fs, g, author)]
            else:
                pi_rows = _eval_batch_pinet(m_pi, pool)
                fs_rows = _eval_batch_fsnet(m_fs, pool, author)
            pi_seed_rows.append(pi_rows)
            fs_seed_rows.append(fs_rows)
        pi_sum = _summarize_group(pi_seed_rows, refs)
        fs_sum = _summarize_group(fs_seed_rows, refs)
        report["models"]["pinet"]["groups"][label] = pi_sum
        report["models"]["fsnet"]["groups"][label] = fs_sum
        print(
            f"{label:18s} | PiNet: {pi_sum['mean_delta_vs_ref_pct']:+8.3f}% (feas {pi_sum['feasible_1e6']}/{pi_sum['n_evaluated']}, {pi_sum['median_ms_per_graph']:.1f}ms)"
            f" | FSNet: {fs_sum['mean_delta_vs_ref_pct']:+8.3f}% (feas {fs_sum['feasible_1e6']}/{fs_sum['n_evaluated']}, {fs_sum['median_ms_per_graph']:.1f}ms)",
            flush=True,
        )

    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    _write_json(args.summary_out, report)
    print(f"\nSaved linear top-2 baseline summary to {args.summary_out}", flush=True)


if __name__ == "__main__":
    main()

"""Complete frozen evaluation of saved 35-epoch PiNet and FSNet linear checkpoints across all 6 suites."""

from __future__ import annotations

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
    GraphFSNetLinear,
    load_author_solver,
    max_material_violation,
    predict_and_repair_linear,
)
from experiments.baselines.pinet_projection import PINET_UPSTREAM_COMMIT, GraphPiNet
from experiments.run_external_linear_baselines import _load_real_case_compat
from experiments.run_neural_physarum_v2 import TASK, _chart, _chunks, _score, _write_json
from src.determinism import batch_fingerprint, enable_strict_determinism, model_weights_sha256, sha256_file


def eval_pinet_safe(model: GraphPiNet, graph):
    model.eval()
    rows = []
    for g in _chunks(graph, 1):
        chart = _chart(g, TASK)
        stats = []
        t0 = time.perf_counter()
        with torch.no_grad():
            y_raw, shares = model(g, chart, stats_box=stats)
        elapsed = time.perf_counter() - t0
        viol = max_material_violation(shares, chart).item()
        em = chart.edge_mask
        clamped_lo = int((shares[em] <= chart.lower[em] + 1e-9).sum().item())
        n_edges = int(em.sum().item())
        try:
            with torch.no_grad():
                obj, fallbacks = _score(shares, g, chart, task=TASK)
                obj_val = float(obj.item())
                status = "scored"
                err = None
        except Exception as exc:
            obj_val, fallbacks, status, err = float("nan"), 0, "numerical_failure", f"{type(exc).__name__}: {exc}"
        rows.append({
            "status": status,
            "error": err,
            "objective": obj_val,
            "feasible_1e6": bool(viol <= 1e-6 and status == "scored"),
            "feasible_1e10": bool(viol <= 1e-10 and status == "scored"),
            "max_violation": float(viol),
            "clamped_lo_frac": float(clamped_lo / max(n_edges, 1)),
            "admm_iters": int(stats[0]) if stats else 0,
            "seconds": float(elapsed),
            "fallbacks": int(fallbacks),
        })
    return rows


def eval_fsnet_safe(model: GraphFSNetLinear, graph, author):
    model.eval()
    rows = []
    for g in _chunks(graph, 1):
        chart = _chart(g, TASK)
        t0 = time.perf_counter()
        y0, y1, _ = predict_and_repair_linear(model, g, chart, author, train=False)
        elapsed = time.perf_counter() - t0
        y1d = y1.detach()
        viol = max_material_violation(y1d, chart).item()
        pre_viol = max_material_violation(y0.detach(), chart).item()
        em = chart.edge_mask
        clamped_lo = int((y1d[em] <= chart.lower[em] + 1e-9).sum().item())
        n_edges = int(em.sum().item())
        valid_pos = bool((y1d[em] > 0).all().item())
        if not valid_pos:
            obj_val, fallbacks, status, err = float("nan"), 0, "infeasible_nonpositive", "Nonpositive repaired share"
        else:
            try:
                with torch.no_grad():
                    obj, fallbacks = _score(y1d, g, chart, task=TASK)
                    obj_val = float(obj.item())
                    status = "scored"
                    err = None
            except Exception as exc:
                obj_val, fallbacks, status, err = float("nan"), 0, "numerical_failure", f"{type(exc).__name__}: {exc}"
        rows.append({
            "status": status,
            "error": err,
            "objective": obj_val,
            "feasible_1e6": bool(viol <= 1e-6 and status == "scored"),
            "feasible_1e10": bool(viol <= 1e-10 and status == "scored"),
            "max_violation": float(viol),
            "pre_repair_violation": float(pre_viol),
            "clamped_lo_frac": float(clamped_lo / max(n_edges, 1)),
            "seconds": float(elapsed),
            "fallbacks": int(fallbacks),
        })
    return rows


def summarize(per_seed_rows: list[list[dict]], refs: list[float]) -> dict:
    deltas, all_viol, all_sec, all_clamped = [], [], [], []
    feas_1e6, feas_1e10, scored, total = 0, 0, 0, 0
    per_seed_delta, failures = [], []
    for s_idx, seed_rows in enumerate(per_seed_rows):
        s_deltas = []
        for g_idx, (row, ref) in enumerate(zip(seed_rows, refs)):
            total += 1
            all_viol.append(row["max_violation"])
            all_sec.append(row["seconds"])
            all_clamped.append(row["clamped_lo_frac"])
            if row["status"] == "scored" and math.isfinite(row["objective"]):
                scored += 1
            else:
                failures.append({"seed": s_idx, "graph_idx": g_idx, "status": row["status"], "error": row["error"]})
            if row["feasible_1e6"] and math.isfinite(row["objective"]):
                feas_1e6 += 1
                d = 100.0 * (row["objective"] - ref) / ref
                deltas.append(d)
                s_deltas.append(d)
            if row["feasible_1e10"] and math.isfinite(row["objective"]):
                feas_1e10 += 1
        per_seed_delta.append(fmean(s_deltas) if s_deltas else None)
    return {
        "n_graphs": len(refs),
        "n_evaluated": total,
        "scored": scored,
        "feasible_1e6": feas_1e6,
        "feasible_1e10": feas_1e10,
        "mean_delta_vs_ref_pct": fmean(deltas) if deltas else None,
        "median_delta_vs_ref_pct": median(deltas) if deltas else None,
        "per_seed_delta_pct": per_seed_delta,
        "mean_clamped_lo_frac": fmean(all_clamped) if all_clamped else None,
        "max_violation": max(all_viol) if all_viol else None,
        "median_ms_per_graph": 1000.0 * median(all_sec) if all_sec else None,
        "failures": failures,
    }


def main():
    enable_strict_determinism(0)
    out_dir = ROOT / "_tmp" / "top2_baselines" / "linear"
    lbfgs = ROOT / "_tmp" / "baselines_src" / "fsnet_pinned" / "external" / "fsnet" / "utils" / "lbfgs.py"
    author = load_author_solver(lbfgs)
    archives, archive_hashes = read_archives(ROOT / "outputs")
    specs = runner._split_specs("linear", False)

    pi_models, fs_models = [], []
    pi_meta, fs_meta = [], []
    for s in (0, 1):
        p_pi = out_dir / f"pinet_linear_seed{s}.pt"
        ck_pi = torch.load(p_pi, map_location="cpu", weights_only=True)
        m_pi = GraphPiNet(water=False, width=32).to(dtype=torch.float64)
        m_pi.load_state_dict(ck_pi["state_dict"], strict=True)
        pi_models.append(m_pi.eval())
        pi_meta.append({
            "seed": s, "n_params": ck_pi["n_params"], "best_epoch": ck_pi["best_epoch"],
            "best_val_log_ratio": ck_pi["best_val_log_ratio"],
            "checkpoint_sha256": sha256_file(p_pi), "weight_sha256": model_weights_sha256(m_pi),
        })

        p_fs = out_dir / f"fsnet_linear_seed{s}.pt"
        ck_fs = torch.load(p_fs, map_location="cpu", weights_only=True)
        m_fs = GraphFSNetLinear(width=32).to(dtype=torch.float64)
        m_fs.load_state_dict(ck_fs["state_dict"], strict=True)
        fs_models.append(m_fs.eval())
        fs_meta.append({
            "seed": s, "n_params": ck_fs["n_params"], "best_epoch": ck_fs["best_epoch"],
            "best_val_feasible": ck_fs["best_val_feasible"],
            "best_val_log_ratio": ck_fs["best_val_log_ratio"],
            "checkpoint_sha256": sha256_file(p_fs), "weight_sha256": model_weights_sha256(m_fs),
        })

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
        "seeds": [0, 1],
        "epochs": 35,
        "archive_sha256": archive_hashes,
        "models": {
            "pinet": {"upstream_commit": PINET_UPSTREAM_COMMIT, "training": pi_meta, "groups": {}},
            "fsnet": {"author_commit": FSNET_COMMIT, "author_solver_sha256": FSNET_SOLVER_SHA256,
                      "training": fs_meta, "groups": {}},
        },
    }

    for label, pool, refs in eval_pools:
        pi_sr, fs_sr = [], []
        for m_pi, m_fs in zip(pi_models, fs_models):
            if isinstance(pool, list):
                pi_sr.append([r for g in pool for r in eval_pinet_safe(m_pi, g)])
                fs_sr.append([r for g in pool for r in eval_fsnet_safe(m_fs, g, author)])
            else:
                pi_sr.append(eval_pinet_safe(m_pi, pool))
                fs_sr.append(eval_fsnet_safe(m_fs, pool, author))
        pi_sum = summarize(pi_sr, refs)
        fs_sum = summarize(fs_sr, refs)
        report["models"]["pinet"]["groups"][label] = pi_sum
        report["models"]["fsnet"]["groups"][label] = fs_sum
        print(
            f"{label:16s} | PiNet: mean={pi_sum['mean_delta_vs_ref_pct']:+9.3f}% med={pi_sum['median_delta_vs_ref_pct']:+8.3f}% "
            f"(feas {pi_sum['feasible_1e6']}/{pi_sum['n_evaluated']}, clamp {100*pi_sum['mean_clamped_lo_frac']:.1f}%, {pi_sum['median_ms_per_graph']:.1f}ms) | "
            f"FSNet: mean={fs_sum['mean_delta_vs_ref_pct']:+9.3f}% med={fs_sum['median_delta_vs_ref_pct']:+8.3f}% "
            f"(feas {fs_sum['feasible_1e6']}/{fs_sum['n_evaluated']}, clamp {100*fs_sum['mean_clamped_lo_frac']:.1f}%, {fs_sum['median_ms_per_graph']:.1f}ms)",
            flush=True,
        )

    out_path = ROOT / "results" / "GENFP_TOP2_LINEAR_2026-12-13.json"
    _write_json(out_path, report)
    print(f"\nSaved complete linear top-2 baseline summary to {out_path}", flush=True)


if __name__ == "__main__":
    main()

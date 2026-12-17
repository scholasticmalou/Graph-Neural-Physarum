"""Train PiNet (ICLR 2026 Oral) on the canonical water protocol and evaluate alongside frozen FSNet.

Matches `GENFP_FSNET_WATER_2026-12-11.md` identically:
- Train: 64 synthetic water networks (N in [16, 26], seed=1101, 2 scenarios)
- Validation: 20 synthetic water networks (N in [16, 26], seed=2202, 2 scenarios)
- Holdout synthetic: ID_N22 (24), OOD_N42 (16)
- Holdout real zero-shot: Hanoi, Pescara, ZhiJiang, Modena, Balerma (same WDNS lambda_fail & d bounds)
- Additional stress test: frozen zero-shot evaluation of PiNet & archived FSNet on paired
  equal-head vs unequal-head N22 multi-reservoir panels (explicitly flagged as zero-shot from equal-head fit).
- Seeds: 0, 1 | Epochs: 35 | Batch size: 8 (280 updates) | Service tolerance: 1e-4 m
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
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

import run_genfp as datasets
from benchmark_np_water_anchors import water_score
from experiments.baselines.fsnet_water import (
    AUTHOR_COMMIT as FSNET_COMMIT,
    AUTHOR_SOLVER_SHA256 as FSNET_SOLVER_SHA256,
    GraphWarmStart,
    load_author_solver,
    predictor_and_repair,
    water_shares,
)
from experiments.baselines.pinet_projection import PINET_UPSTREAM_COMMIT, GraphPiNet
from experiments.run_neural_physarum_v2 import _chunks, _write_json
from experiments.train_np_water_anchors import SCORE_KEYS, SERVICE_TOL_M, selection_metrics
from src.determinism import batch_fingerprint, enable_strict_determinism, model_weights_sha256, sha256_file
from src.genfp_rollout import run_genfp
from src.hanoi_hydraulics import HydraulicConvergenceError, load_epanet_wdn, track_gga_calls
from src.neural_physarum_v2 import uniform_native_shares
from src.transport_feedback import HydraulicTransportFeedback
from water_boundary_head_pair import ADAPTER as UNEQ_ADAPTER, paired_panel


SEEDS = (0, 1)
EPOCHS = 35
BATCH_SIZE = 8
GRAD_CLIP = 1.0


def _load_real_wdn_compat(name: str, adapter: HydraulicTransportFeedback):
    """Load real EPANET WDN resolving Hanoi.inp from either worktree or repo root."""
    lam, lower, upper = datasets.WDNS[name]
    configured = replace(adapter, lambda_fail=lam, native_min=lower, native_max=upper)
    if name == "hanoi":
        for cand in (ROOT / "archive" / "raw_data" / "Hanoi.inp",
                     ROOT.parents[1] / "archive" / "raw_data" / "Hanoi.inp"):
            if cand.exists():
                from src.hanoi_hydraulics import load_hanoi_network
                graph, _ = load_hanoi_network(inp_path=cand, dtype=torch.float64)
                return graph, configured
    graph, _ = load_epanet_wdn(name, dtype=torch.float64)
    return graph, configured


def _record(metrics, index=0):
    out = {key: float(metrics[key][index].item()) for key in SCORE_KEYS}
    if not all(math.isfinite(x) for x in out.values()) or out["total"] <= 0:
        raise FloatingPointError("Nonfinite or nonpositive exact water score")
    return out


@torch.no_grad()
def _compute_water_log_scale_refs(batch, adapter: HydraulicTransportFeedback):
    """Initial uniform-design water score per graph (additive log-constant: exact same grad & val rank)."""
    rows, vals = [], []
    for g in _chunks(batch, 1):
        chart = adapter.coordinates(g)
        x0 = uniform_native_shares(chart)
        sc = water_score(x0, chart, g, adapter)
        v = float(sc["total"].item())
        vals.append(v)
        rows.append({
            "inputs_sha256": batch_fingerprint(g),
            "anchors": {"15": {
                "total": v,
                "nom_max_deficit": float(sc["nom_max_deficit"].item()),
            }},
        })
    return torch.tensor(vals, dtype=torch.float64, device=batch.lengths.device), rows


@torch.no_grad()
def eval_pinet_water(model: GraphPiNet, graph, adapter: HydraulicTransportFeedback):
    model.eval()
    rows = []
    for one in _chunks(graph, 1):
        chart = adapter.coordinates(one)
        stats = []
        t0 = time.perf_counter()
        try:
            with track_gga_calls() as calls:
                _, shares = model(one, chart, emergency_offset=adapter.n1_h_min_offset, stats_box=stats)
            elapsed = time.perf_counter() - t0
            chart.require_feasible(shares, atol=1e-10)
            sc = _record(water_score(shares, chart, one, adapter))
            rows.append({
                "inputs_sha256": batch_fingerprint(one),
                "status": "scored",
                "anchors": {"15": sc},
                "admm_iters": int(stats[0]) if stats else 0,
                "calls": calls.to_dict(),
                "seconds": float(elapsed),
            })
        except (HydraulicConvergenceError, FloatingPointError) as exc:
            rows.append({
                "inputs_sha256": batch_fingerprint(one),
                "status": "hydraulic_failure",
                "error": str(exc),
                "anchors": {"15": None},
                "seconds": float(time.perf_counter() - t0),
            })
    return rows


def eval_fsnet_water(model: GraphWarmStart, graph, adapter: HydraulicTransportFeedback, author):
    model.eval()
    rows = []
    for one in _chunks(graph, 1):
        t0 = time.perf_counter()
        try:
            with track_gga_calls() as calls:
                y0, y1, chart, _ = predictor_and_repair(model, one, adapter, author, train=False)
            elapsed = time.perf_counter() - t0
            with torch.no_grad():
                shares = water_shares(y1, chart)
                chart.require_feasible(shares, atol=1e-10)
                sc = _record(water_score(shares, chart, one, adapter))
                raw = _record(water_score(water_shares(y0, chart), chart, one, adapter))
            rows.append({
                "inputs_sha256": batch_fingerprint(one),
                "status": "scored",
                "anchors": {"15": sc},
                "prediction_score": raw,
                "calls": calls.to_dict(),
                "seconds": float(elapsed),
            })
        except (HydraulicConvergenceError, FloatingPointError) as exc:
            rows.append({
                "inputs_sha256": batch_fingerprint(one),
                "status": "hydraulic_failure",
                "error": str(exc),
                "anchors": {"15": None},
                "seconds": float(time.perf_counter() - t0),
            })
    return rows


def train_pinet_water(train, val, train_refs, val_unit_rows, adapter: HydraulicTransportFeedback,
                      seed: int, epochs: int, out_dir: Path):
    enable_strict_determinism(seed)
    model = GraphPiNet(water=True, width=32).to(dtype=torch.float64)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    n_train = train.batch_size
    n_params = sum(p.numel() for p in model.parameters())

    def validate():
        rows = eval_pinet_water(model, val, adapter)
        if any(r["status"] != "scored" for r in rows):
            return 0, float("inf")
        return selection_metrics(rows, val_unit_rows)

    best_serv, best_lr = validate()
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history = [{"epoch": 0, "service": best_serv, "log_ratio": best_lr}]
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        losses = []
        for start in range(0, n_train, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            sub = train.slice(idx)
            refs = train_refs[idx]
            chart = adapter.coordinates(sub)
            opt.zero_grad(set_to_none=True)
            _, shares = model(sub, chart, emergency_offset=adapter.n1_h_min_offset)
            obj = water_score(shares, chart, sub, adapter)["total"]
            loss = (obj / refs).log().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite PiNet water loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            losses.append(loss.item())
        serv, lr = validate()
        history.append({"epoch": epoch, "train_loss": fmean(losses), "service": serv, "log_ratio": lr})
        if (-serv, lr) < (-best_serv, best_lr):
            best_serv, best_lr, best_epoch = serv, lr, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch in (1, 5, 10, 20, 35) or epoch == epochs:
            print(f"[PiNet-Water s{seed}] ep={epoch:02d}/{epochs} train={fmean(losses):+.5f} val_serv={serv}/{val.batch_size} val_lr={lr:+.5f} best=({best_serv},{best_lr:+.5f})@{best_epoch}", flush=True)

    train_seconds = time.perf_counter() - t0
    model.load_state_dict(best_state)
    ckpt = out_dir / f"pinet_water_seed{seed}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "seed": seed, "best_epoch": best_epoch,
                "best_val_service": best_serv, "best_val_log_ratio": best_lr,
                "n_params": n_params, "upstream_commit": PINET_UPSTREAM_COMMIT}, ckpt)
    return model.eval(), {
        "seed": seed, "n_params": n_params, "best_epoch": best_epoch,
        "best_val_service": best_serv, "best_val_log_ratio": best_lr,
        "train_seconds": train_seconds, "checkpoint_sha256": sha256_file(ckpt),
        "weight_sha256": model_weights_sha256(model), "history": history,
    }


def summarize_water_rows(per_seed_rows: list[list[dict]]) -> dict:
    attempted, scored, service = 0, 0, 0
    totals_all, totals_q, diss_q, n1_q, defs, secs, gga_totals = [], [], [], [], [], [], []
    for seed_rows in per_seed_rows:
        for r in seed_rows:
            attempted += 1
            secs.append(r["seconds"])
            if r["status"] != "scored":
                continue
            scored += 1
            a = r["anchors"]["15"]
            totals_all.append(a["total"])
            defs.append(a["nom_max_deficit"])
            if "calls" in r:
                gga_totals.append(sum(v for k, v in r["calls"].items() if isinstance(v, (int, float)) and k.endswith("_calls")))
            if a["nom_max_deficit"] <= SERVICE_TOL_M:
                service += 1
                totals_q.append(a["total"])
                diss_q.append(a["nom_diss_kw"])
                n1_q.append(a["mean_n1_obj"])
    return {
        "attempted": attempted,
        "scored": scored,
        "service": service,
        "mean_deficit_m": fmean(defs) if defs else float("nan"),
        "max_deficit_m": max(defs) if defs else float("nan"),
        "mean_total_all": fmean(totals_all) if totals_all else float("nan"),
        "mean_total_qualified": fmean(totals_q) if totals_q else None,
        "mean_dissipation_qualified": fmean(diss_q) if diss_q else None,
        "mean_n1_qualified": fmean(n1_q) if n1_q else None,
        "median_ms_per_graph": 1000.0 * median(secs) if secs else float("nan"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "_tmp" / "top2_baselines" / "water")
    parser.add_argument("--summary-out", type=Path, default=ROOT / "results" / "GENFP_TOP2_WATER_2026-12-13.json")
    parser.add_argument("--fsnet-dir", type=Path, default=ROOT / "_tmp" / "baselines_src" / "fsnet_pinned")
    args = parser.parse_args()

    adapter = HydraulicTransportFeedback()
    specs = datasets._split_specs("water", False)
    train = datasets.generate_synthetic_water_dataset(**specs["train"], dtype=torch.float64)
    val = datasets.generate_synthetic_water_dataset(**specs["validation"], dtype=torch.float64)
    id_set = datasets.generate_synthetic_water_dataset(**specs["id"], dtype=torch.float64)
    ood_set = datasets.generate_synthetic_water_dataset(**specs["ood42"], dtype=torch.float64)

    print(f"Computing initial log-scale refs for train={train.batch_size}, val={val.batch_size}...", flush=True)
    train_refs, _ = _compute_water_log_scale_refs(train, adapter)
    _, val_unit_rows = _compute_water_log_scale_refs(val, adapter)

    report = {
        "date": "2026-12-13",
        "adapter": asdict(adapter),
        "service_tol_m": SERVICE_TOL_M,
        "seeds": list(SEEDS),
        "epochs": args.epochs,
        "split_sha256": {
            "train": batch_fingerprint(train), "validation": batch_fingerprint(val),
            "id": batch_fingerprint(id_set), "ood42": batch_fingerprint(ood_set),
        },
        "pinet": {"upstream_commit": PINET_UPSTREAM_COMMIT, "training": [], "cases": {}},
        "fsnet_archived_replay": {"author_commit": FSNET_COMMIT, "author_solver_sha256": FSNET_SOLVER_SHA256, "cases": {}},
    }

    pinet_models = []
    for seed in SEEDS:
        m, info = train_pinet_water(train, val, train_refs, val_unit_rows, adapter, seed, args.epochs, args.out_dir)
        pinet_models.append(m)
        report["pinet"]["training"].append(info)

    # Load archived FSNet Water models (verified from GENFP_FSNET_WATER_ARTIFACTS_2026-12-11.tar.gz)
    author = load_author_solver(args.fsnet_dir / "external" / "fsnet" / "utils" / "lbfgs.py")
    fsnet_ckpts = [args.fsnet_dir / "fit" / "seed0" / "best.pt", args.fsnet_dir / "fit_recovered" / "seed1" / "best.pt"]
    fsnet_models = []
    for p in fsnet_ckpts:
        ck = torch.load(p, map_location="cpu", weights_only=True)
        m = GraphWarmStart().to(dtype=torch.float64)
        m.load_state_dict(ck["state_dict"], strict=True)
        fsnet_models.append(m.eval())

    # Evaluate PiNet on synthetic ID/OOD42 + 5 real cities
    print("\n=== EVALUATING FROZEN PINET ON SYNTHETIC & 5 REAL WATER NETWORKS ===", flush=True)
    for cname, batch, cfg in [("id", id_set, adapter), ("ood42", ood_set, adapter)]:
        pi_rows = [eval_pinet_water(m, batch, cfg) for m in pinet_models]
        pi_sum = summarize_water_rows(pi_rows)
        report["pinet"]["cases"][cname] = pi_sum
        print(f"[PiNet] {cname:10s}: serv={pi_sum['service']}/{pi_sum['attempted']} mean_def={pi_sum['mean_deficit_m']:.4f}m total_q={pi_sum['mean_total_qualified']} ({pi_sum['median_ms_per_graph']:.1f}ms)", flush=True)

    for city in datasets.WDNS:
        g_city, cfg_city = _load_real_wdn_compat(city, adapter)
        pi_rows = [eval_pinet_water(m, g_city, cfg_city) for m in pinet_models]
        pi_sum = summarize_water_rows(pi_rows)
        report["pinet"]["cases"][city] = pi_sum
        print(f"[PiNet] {city:10s}: serv={pi_sum['service']}/{pi_sum['attempted']} mean_def={pi_sum['mean_deficit_m']:.4f}m total_q={pi_sum['mean_total_qualified']} ({pi_sum['median_ms_per_graph']:.1f}ms)", flush=True)

    # Zero-shot Equal vs Unequal-Head multi-reservoir stress test (N22, 12 graphs, lambda_fail=0)
    print("\n=== ZERO-SHOT MULTI-RESERVOIR UNEQUAL-HEAD STRESS TEST (N22, 12 GRAPHS) ===", flush=True)
    eq_n22, alt_n22 = paired_panel((12, 18, 26, 71276))
    for tag, grp in (("n22_equal_head_zs", eq_n22), ("n22_unequal_head_zs", alt_n22)):
        pi_rows = [eval_pinet_water(m, grp, UNEQ_ADAPTER) for m in pinet_models]
        fs_rows = [eval_fsnet_water(m, grp, UNEQ_ADAPTER, author) for m in fsnet_models]
        pi_sum = summarize_water_rows(pi_rows)
        fs_sum = summarize_water_rows(fs_rows)
        report["pinet"]["cases"][tag] = pi_sum
        report["fsnet_archived_replay"]["cases"][tag] = fs_sum
        print(
            f"{tag:22s} | PiNet: serv={pi_sum['service']}/{pi_sum['attempted']} diss_q={pi_sum['mean_dissipation_qualified']} ({pi_sum['median_ms_per_graph']:.1f}ms)"
            f" | FSNet: serv={fs_sum['service']}/{fs_sum['attempted']} diss_q={fs_sum['mean_dissipation_qualified']} ({fs_sum['median_ms_per_graph']:.1f}ms)",
            flush=True,
        )

    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    _write_json(args.summary_out, report)
    print(f"\nSaved water top-2 baseline summary to {args.summary_out}", flush=True)


if __name__ == "__main__":
    main()

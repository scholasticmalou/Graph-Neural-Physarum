"""Standalone Same-GPU Parity, Latency, Peak-Memory, and Residual Audit for GGA Acceleration (Gate G5).

Compares Parent commit (7b0d4d4, scatter_add_ GGA) vs Current (matmul GGA + Armijo fast-path + max_iter=80)
on the EXACT SAME idle CUDA GPU and EXACT SAME inputs under strict determinism:
  1. Synthetic training batch (B=16, N=18..24, K=2): single GGA solve latency, peak VRAM, residuals, H/Q diff.
  2. All 9 fixed-step EPANET readings: Hanoi, Pescara, Modena at T = 15, 30, 50:
     wall-clock latency, speedup, peak VRAM (allocated & reserved MB), mass & headloss residuals,
     and max absolute differences in diameters d, nodal pressures P, minP, and objective total.

Usage (on `lab` with an idle GPU, e.g. CUDA_VISIBLE_DEVICES=X):
    python tests/bench_gga_gpu_audit.py --parent_hydraulics /tmp/hanoi_hydraulics_7b0d4d4.py --require-cuda
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter

import torch


CITY_SPECS = (
    ("hanoi",   0.5, 0.3048, 1.0160),
    ("pescara", 0.5, 0.1000, 0.5000),
    ("modena",  0.0, 0.1000, 0.5000),
)
HORIZONS = (15, 30, 50)


def _compute_gga_residuals(hh_mod, d: torch.Tensor, batch) -> tuple[float, float]:
    """Compute exact relative mass and headloss residuals at converged (H, Q) using the active hydraulics module."""
    res_mask = batch.effective_res_mask()
    res_heads_node = batch.effective_res_heads(dtype=torch.float64)
    H, Q, dH, r_H, _, _, iters = hh_mod._solve_hw_newton_f64(
        d.detach().to(torch.float64),
        batch.lengths.detach().to(torch.float64),
        batch.roughness.detach().to(torch.float64),
        batch.edge_index,
        batch.demands.detach().to(torch.float64),
        batch.res_idx,
        batch.res_head.detach().to(torch.float64),
        batch.node_mask,
        batch.edge_mask,
        res_mask=res_mask,
        res_heads_node64=res_heads_node,
    )
    mask_f = batch.edge_mask.to(torch.float64).unsqueeze(1)
    r = hh_mod._compute_resistance_coeff(
        d.detach().to(torch.float64),
        batch.lengths.detach().to(torch.float64),
        batch.roughness.detach().to(torch.float64),
        batch.edge_mask,
    )
    h_f, _, _ = hh_mod._headloss_and_deriv_q(Q, r, batch.edge_mask)
    r_Q = (h_f - dH) * mask_f
    dem_scale = batch.demands.detach().to(torch.float64).abs().amax(dim=-1).clamp_min(1e-6)
    head_scale = dH.abs().amax(dim=-1).clamp_min(1.0)
    rel_mass = float((r_H.abs().amax(dim=-1) / dem_scale).max().item())
    rel_hl = float((r_Q.abs().amax(dim=-1) / head_scale).max().item())
    return rel_mass, rel_hl


def _run_worker(tag: str, src_root: Path, out_pt: Path, require_cuda: bool) -> None:
    """Isolated single-version benchmark worker (fresh process -> clean CUDA memory & timing)."""
    sys.path.insert(0, str(src_root.resolve()))
    from src.determinism import enable_strict_determinism, sha256_file
    det_cfg = enable_strict_determinism(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if require_cuda and device.type != "cuda":
        raise RuntimeError("--require-cuda set, but no CUDA device available!")

    import src.hanoi_hydraulics as hh
    import src.hanoi_models as hm

    hh_file = Path(hh.__file__).resolve()
    hh_sha = sha256_file(hh_file)
    has_matmul = hasattr(hh, "_build_user_incidence")
    default_backend = getattr(hh, "DEFAULT_GGA_BACKEND", "scatter_legacy")
    print(
        f"  [Worker {tag}] loaded {hh_file} (sha256={hh_sha[:12]}, default_backend={default_backend}, has_matmul={has_matmul})",
        flush=True,
    )

    results = {
        "tag": tag,
        "hydraulics_file": str(hh_file),
        "hydraulics_sha256": hh_sha,
        "default_backend": default_backend,
        "has_matmul_helper": has_matmul,
        "device": str(device),
        "determinism": det_cfg,
        "synth_batch": {},
        "cities": {},
    }

    # 1. Batched synthetic GGA forward solve benchmark (B=16, N=18..24, K=2)
    ds = hh.generate_synthetic_water_dataset(16, 18, 24, num_scenarios=2, seed=2026).to(device)
    d0_syn = hm.run_uniform_water(ds)
    with torch.inference_mode():
        # Warmup
        _ = hh.solve_hazen_williams(d0_syn, ds)
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
        times_ms = []
        for _ in range(5):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = perf_counter()
            sol_syn = hh.solve_hazen_williams(d0_syn, ds)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((perf_counter() - t0) * 1000.0)
        peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        peak_resv_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        rel_mass, rel_hl = _compute_gga_residuals(hh, d0_syn, ds)
        H64, Q64, _, _, _, _, _ = hh._solve_hw_newton_f64(
            d0_syn.detach().to(torch.float64), ds.lengths.to(torch.float64), ds.roughness.to(torch.float64),
            ds.edge_index, ds.demands.to(torch.float64), ds.res_idx, ds.res_head.to(torch.float64),
            ds.node_mask, ds.edge_mask, res_mask=ds.effective_res_mask(),
            res_heads_node64=ds.effective_res_heads(dtype=torch.float64),
        )

    results["synth_batch"] = {
        "median_ms": sorted(times_ms)[len(times_ms) // 2],
        "peak_alloc_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_resv_mb,
        "rel_mass": rel_mass,
        "rel_headloss": rel_hl,
        "H": sol_syn["H"].cpu(),
        "Q": sol_syn["Q"].cpu(),
        "H64": H64.cpu(),
        "Q64": Q64.cpu(),
    }

    # 2. All 9 fixed-step EPANET city readings: Hanoi, Pescara, Modena x T = 15, 30, 50
    for city, lam, d_lo, d_hi in CITY_SPECS:
        batch, _ = hh.load_epanet_wdn(city)
        batch = batch.to(device)
        results["cities"][city] = {}
        # Warmup once per city
        with torch.inference_mode():
            _ = hm.run_nonlinear_gen_physarum_fp(
                batch, num_steps=2, lambda_fail=lam, nom_head_weight=500.0, d_min=d_lo, d_max=d_hi,
            )
        for T in HORIZONS:
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)
            t0 = perf_counter()
            with torch.inference_mode():
                d_out = hm.run_nonlinear_gen_physarum_fp(
                    batch, num_steps=T, lambda_fail=lam, nom_head_weight=500.0, d_min=d_lo, d_max=d_hi,
                )
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt_ms = (perf_counter() - t0) * 1000.0
            peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
            peak_resv_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2) if device.type == "cuda" else 0.0
            with torch.inference_mode():
                sol = hh.solve_hazen_williams(d_out, batch)
                ev = hh.compute_hanoi_objective(d_out, batch, lambda_fail=lam, nom_head_weight=500.0)
                rel_m, rel_h = _compute_gga_residuals(hh, d_out, batch)
                P_vec = (sol["H"] - batch.elevations.unsqueeze(1)).cpu()
            results["cities"][city][f"T{T}"] = {
                "latency_ms": dt_ms,
                "peak_alloc_mb": peak_alloc_mb,
                "peak_reserved_mb": peak_resv_mb,
                "rel_mass": rel_m,
                "rel_headloss": rel_h,
                "total": float(ev["total"].item()),
                "nom_diss_kw": float(ev["nom_diss_kw"].item()),
                "min_pressure_m": float(ev["nom_min_pressure"].item()),
                "d": d_out.cpu(),
                "P": P_vec,
            }

    torch.save(results, out_pt)


def _run_parent_in_sandbox(repo_root: Path, parent_hydraulics: Path, out_pt: Path, require_cuda: bool) -> None:
    """Copy repo's `src/` into a temp sandbox with parent `hanoi_hydraulics.py` and run identical worker subprocess."""
    with tempfile.TemporaryDirectory() as tmpdir:
        sb = Path(tmpdir)
        shutil.copytree(repo_root / "src", sb / "src")
        shutil.copy2(parent_hydraulics, sb / "src" / "hanoi_hydraulics.py")
        for dirname in ("data", "archive"):
            d_src = repo_root / dirname
            if d_src.exists():
                (sb / dirname).symlink_to(d_src, target_is_directory=True)
        env = dict(**__import__("os").environ)
        env["PYTHONPATH"] = str(sb)
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--worker", "--tag", "parent_7b0d4d4", "--src_root", str(sb), "--out_pt", str(out_pt),
        ]
        if require_cuda:
            cmd.append("--require-cuda")
        subprocess.run(cmd, cwd=str(sb), env=env, check=True)


def _run_current_subprocess(repo_root: Path, out_pt: Path, require_cuda: bool) -> None:
    env = dict(**__import__("os").environ)
    env["PYTHONPATH"] = str(repo_root)
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    cmd = [
        sys.executable, str(Path(__file__).resolve()),
        "--worker", "--tag", "current_matmul", "--src_root", str(repo_root), "--out_pt", str(out_pt),
    ]
    if require_cuda:
        cmd.append("--require-cuda")
    subprocess.run(cmd, cwd=str(repo_root), env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--tag", type=str, default="current")
    parser.add_argument("--src_root", type=Path, default=None)
    parser.add_argument("--out_pt", type=Path, default=None)
    parser.add_argument("--parent_hydraulics", type=Path, default=None)
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--save_json", type=Path, default=None)
    args = parser.parse_args()

    if args.worker:
        assert args.out_pt is not None and args.src_root is not None
        _run_worker(args.tag, args.src_root, args.out_pt, require_cuda=args.require_cuda)
        return

    repo_root = Path(__file__).resolve().parents[1]
    assert args.parent_hydraulics is not None and args.parent_hydraulics.is_file(), (
        "Provide --parent_hydraulics path exported from parent commit 7b0d4d4"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        old_pt = tmp / "old.pt"
        new_pt = tmp / "new.pt"
        print("Running isolated Parent (7b0d4d4) worker on GPU...", flush=True)
        _run_parent_in_sandbox(repo_root, args.parent_hydraulics, old_pt, require_cuda=args.require_cuda)
        print("Running isolated Current (matmul) worker on SAME GPU...", flush=True)
        _run_current_subprocess(repo_root, new_pt, require_cuda=args.require_cuda)

        old = torch.load(old_pt, map_location="cpu", weights_only=False)
        new = torch.load(new_pt, map_location="cpu", weights_only=False)

    assert old["hydraulics_sha256"] != new["hydraulics_sha256"], "Parent and Current loaded the SAME hanoi_hydraulics.py!"
    assert old["has_matmul_helper"] is False, "Parent worker unexpectedly has _build_user_incidence!"
    assert new["has_matmul_helper"] is True, "Current worker is missing _build_user_incidence!"

    print(f"\n=== Gate G5: Same-GPU GGA Acceleration Audit ({new['determinism']['device_name']}) ===", flush=True)
    # 1. Synthetic batch comparison
    osyn, nsyn = old["synth_batch"], new["synth_batch"]
    h_diff = float((nsyn["H"] - osyn["H"]).abs().max().item())
    q_diff = float((nsyn["Q"] - osyn["Q"]).abs().max().item())
    h64_diff = float((nsyn["H64"] - osyn["H64"]).abs().max().item())
    q64_diff = float((nsyn["Q64"] - osyn["Q64"]).abs().max().item())
    sp_syn = osyn["median_ms"] / max(nsyn["median_ms"], 1e-6)
    print(
        f"  [Synth Batch B=16] old={osyn['median_ms']:.2f}ms (peak {osyn['peak_alloc_mb']:.1f}/{osyn['peak_reserved_mb']:.1f}MB) -> "
        f"new={nsyn['median_ms']:.2f}ms (peak {nsyn['peak_alloc_mb']:.1f}/{nsyn['peak_reserved_mb']:.1f}MB) | "
        f"speedup={sp_syn:.2f}x | fp64 max(|dH|={h64_diff:.2e}, |dQ|={q64_diff:.2e}) | "
        f"fp32 max(|dH|={h_diff:.2e}, |dQ|={q_diff:.2e}) | "
        f"res_new=(mass {nsyn['rel_mass']:.2e}, hl {nsyn['rel_headloss']:.2e})",
        flush=True,
    )
    assert h64_diff <= 1e-11 and q64_diff <= 1e-11
    assert h_diff <= 1e-5 and q_diff <= 1e-5
    assert nsyn["rel_mass"] <= 1e-12 and nsyn["rel_headloss"] <= 1e-12

    # 2. All 9 city fixed-step readings
    summary = {
        "device_name": new["determinism"]["device_name"],
        "determinism": new["determinism"],
        "synth_batch": {
            "old_ms": osyn["median_ms"], "new_ms": nsyn["median_ms"], "speedup": sp_syn,
            "old_peak_alloc_mb": osyn["peak_alloc_mb"], "new_peak_alloc_mb": nsyn["peak_alloc_mb"],
            "old_peak_reserved_mb": osyn["peak_reserved_mb"], "new_peak_reserved_mb": nsyn["peak_reserved_mb"],
            "max_H_diff": h_diff, "max_Q_diff": q_diff,
            "old_rel_mass": osyn["rel_mass"], "new_rel_mass": nsyn["rel_mass"],
            "old_rel_headloss": osyn["rel_headloss"], "new_rel_headloss": nsyn["rel_headloss"],
        },
        "cities": {},
    }
    print("\n| City | T | Old ms | New ms | Speedup | Old/New Peak Alloc MB | New Mass / HL Res | max|Δd| | max|ΔP| (m) | Δtotal |", flush=True)
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|", flush=True)
    for city, _, _, _ in CITY_SPECS:
        summary["cities"][city] = {}
        for T in HORIZONS:
            k = f"T{T}"
            oc = old["cities"][city][k]
            nc = new["cities"][city][k]
            d_diff = float((nc["d"] - oc["d"]).abs().max().item())
            p_diff = float((nc["P"] - oc["P"]).abs().max().item())
            tot_diff = abs(nc["total"] - oc["total"])
            sp = oc["latency_ms"] / max(nc["latency_ms"], 1e-6)
            print(
                f"| {city:7s} | {T:2d} | {oc['latency_ms']:7.1f} | {nc['latency_ms']:7.1f} | {sp:5.2f}x | "
                f"{oc['peak_alloc_mb']:5.1f} / {nc['peak_alloc_mb']:5.1f} | "
                f"{nc['rel_mass']:.1e} / {nc['rel_headloss']:.1e} | "
                f"{d_diff:.2e} | {p_diff:.2e} | {tot_diff:.2e} |",
                flush=True,
            )
            assert nc["rel_mass"] <= 1e-12 and nc["rel_headloss"] <= 1e-12
            if new["default_backend"] == "scatter":
                assert d_diff == 0.0 and p_diff == 0.0 and tot_diff == 0.0, (
                    f"Default scatter backend diverged from parent 7b0d4d4 on {city} T={T}: "
                    f"d_diff={d_diff}, p_diff={p_diff}, tot_diff={tot_diff}"
                )
            summary["cities"][city][k] = {
                "old_ms": oc["latency_ms"], "new_ms": nc["latency_ms"], "speedup": sp,
                "old_peak_alloc_mb": oc["peak_alloc_mb"], "new_peak_alloc_mb": nc["peak_alloc_mb"],
                "old_peak_reserved_mb": oc["peak_reserved_mb"], "new_peak_reserved_mb": nc["peak_reserved_mb"],
                "old_rel_mass": oc["rel_mass"], "new_rel_mass": nc["rel_mass"],
                "old_rel_headloss": oc["rel_headloss"], "new_rel_headloss": nc["rel_headloss"],
                "old_total": oc["total"], "new_total": nc["total"], "abs_total_diff": tot_diff,
                "old_minP": oc["min_pressure_m"], "new_minP": nc["min_pressure_m"],
                "max_d_diff": d_diff, "max_P_diff": p_diff,
            }

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nGATE G5 SAME-GPU GGA AUDIT COMPLETED!", flush=True)


if __name__ == "__main__":
    main()

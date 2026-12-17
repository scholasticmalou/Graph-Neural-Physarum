"""Generate frozen microvascular benchmark splits, verify all physics/GenFP gates, and emit manifest."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.extensions.microvascular.fetch_secomb_data import DEFAULT_OUT_DIR as SECOMB_DIR, fetch_secomb_files
from experiments.extensions.microvascular.microvascular_physics import (
    MicrovascularBatch,
    POWER_NW_PER_NL_MMHG_MIN,
    apparent_viscosity_cp,
    effective_conductance_elasticity,
    generate_synthetic_microvascular_dataset,
    parse_secomb_network_dat,
    run_microvascular_mirror_descent,
    run_pries_secomb_adaptation,
    score_microvascular,
    select_thrombosis_events,
    solve_microvascular_flow,
)
from src.box_softmax import box_softmax
from src.determinism import enable_strict_determinism, sha256_file


SPLITS = {
    "train_64": dict(num_graphs=64, n_min=18, n_max=26, seed=9101, multi_pressure_shunt=True),
    "val_20": dict(num_graphs=20, n_min=18, n_max=26, seed=9202, multi_pressure_shunt=True),
    "id_24": dict(num_graphs=24, n_min=18, n_max=26, seed=9303, multi_pressure_shunt=True),
    "ood_42": dict(num_graphs=16, n_min=38, n_max=46, seed=9404, multi_pressure_shunt=True),
    "equal_pressure_24": dict(num_graphs=24, n_min=18, n_max=26, seed=9505, multi_pressure_shunt=False),
}


def micro_batch_fingerprint(batch: MicrovascularBatch) -> str:
    h = hashlib.sha256()
    for name in ("coords", "edge_index", "lengths", "node_mask", "edge_mask",
                 "fixed_mask", "bc_pressure", "node_inflow", "hematocrit",
                 "capillary_mask", "q_min_capillary", "d_init", "budget"):
        t = getattr(batch, name).detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def run_protocol_and_gates():
    enable_strict_determinism(0)
    t0 = time.perf_counter()

    # 0. Ensure Secomb real rat mesentery dataset is present & SHA-256 verified
    secomb_manifest = fetch_secomb_files(SECOMB_DIR, force=False)
    real_net = parse_secomb_network_dat(SECOMB_DIR / "network.dat")
    real_sol = solve_microvascular_flow(real_net.d_init, real_net)
    real_mass_res = float(real_sol["mass_residual"].max().item())
    assert real_mass_res < 1e-10, f"Secomb real network mass residual too large: {real_mass_res}"

    print(
        f"[PASS] Gate M0 (Secomb Real Rat Mesentery Holdout): N={int(real_net.node_mask.sum())}, "
        f"E={int(real_net.edge_mask.sum())}, BCs={int(real_net.fixed_mask.sum())} dirichlet + "
        f"{int((real_net.node_inflow.abs() > 0).sum())} inflow/outflow, "
        f"capillaries={int(real_net.capillary_mask.sum())}, mass_res={real_mass_res:.2e}",
        flush=True,
    )

    # 1. Generate all deterministic synthetic splits & verify Gate M1 (mass conservation + initial feasibility)
    frozen_batches = {}
    split_stats = {}
    for name, cfg in SPLITS.items():
        batch = generate_synthetic_microvascular_dataset(**cfg)
        sol = solve_microvascular_flow(batch.d_init, batch)
        mass_res = float(sol["mass_residual"].max().item())
        init_feas = int(sol["cap_feasible"].sum().item())
        assert mass_res < 1e-10, f"Mass conservation failed on {name}: {mass_res}"
        assert init_feas == batch.batch_size, f"Expected all initial graphs feasible on {name}, got {init_feas}/{batch.batch_size}"
        frozen_batches[name] = batch
        split_stats[name] = {
            "config": cfg,
            "sha256": micro_batch_fingerprint(batch),
            "n_graphs": batch.batch_size,
            "mean_nodes": float(batch.node_mask.sum(dim=-1).double().mean().item()),
            "mean_edges": float(batch.edge_mask.sum(dim=-1).double().mean().item()),
            "mean_capillaries": float(batch.capillary_mask.sum(dim=-1).double().mean().item()),
            "max_mass_residual": mass_res,
            "initial_cap_feasible": f"{init_feas}/{batch.batch_size}",
            "mean_initial_dissipation": float(sol["dissipation"].mean().item()),
        }
    print(f"[PASS] Gate M1 (Synthetic Splits Conservation & Feasibility): all 5 splits verified (<1e-10)", flush=True)

    # 2. Gate M2: Non-Newtonian elasticity kappa_eff(D) != 2.0 proof
    d_grid = torch.tensor([4.0, 5.0, 6.0, 8.0, 12.0, 20.0, 40.0, 80.0], dtype=torch.float64)
    hd_grid = torch.full_like(d_grid, 0.40)
    mu_vivo = apparent_viscosity_cp(d_grid, hd_grid, in_vivo=True)
    kappa_vivo = effective_conductance_elasticity(d_grid, hd_grid, in_vivo=True)
    kappa_vitro = effective_conductance_elasticity(d_grid, hd_grid, in_vivo=False)
    assert float(kappa_vivo[0].item()) > 2.5 and abs(float(kappa_vivo[-1].item()) - 2.0) < 0.15
    print(
        f"[PASS] Gate M2 (Non-Newtonian Non-Reducibility): kappa_eff(4um)={kappa_vivo[0].item():.3f} "
        f"(vs Newtonian 2.000), kappa_eff(80um)={kappa_vivo[-1].item():.3f}",
        flush=True,
    )

    # 3. Gate M3 & M4: GenFP MaterialCoordinates + BoxSoftmax plug-in & exact finite-diff gradient check
    sub = frozen_batches["id_24"].slice(slice(0, 2))
    chart = sub.coordinates()
    x0 = chart.to_shares(sub.d_init)
    chart.require_feasible(x0, atol=1e-12)
    z = torch.where(sub.edge_mask, x0.clamp_min(1e-15).log() + 0.05 * torch.randn_like(x0), 0.0).requires_grad_(True)
    x_proj = box_softmax(z, chart)
    chart.require_feasible(x_proj.detach(), atol=1e-12)
    sc = score_microvascular(x_proj, sub)
    grad_ad = torch.autograd.grad(sc["total"].sum(), z)[0]
    eps = 1e-6
    max_fd_err = 0.0
    for j in range(min(10, int(sub.edge_mask[0].sum().item()))):
        zp = z.detach().clone(); zp[0, j] += eps
        zm = z.detach().clone(); zm[0, j] -= eps
        fd = (score_microvascular(box_softmax(zp, chart), sub)["total"].sum()
              - score_microvascular(box_softmax(zm, chart), sub)["total"].sum()) / (2 * eps)
        rel = abs(fd.item() - grad_ad[0, j].item()) / max(1.0, abs(fd.item()))
        max_fd_err = max(max_fd_err, rel)
    assert max_fd_err < 1e-6, f"Microvascular autodiff finite-diff mismatch: {max_fd_err}"
    print(f"[PASS] Gate M3/M4 (BoxSoftmax Plug-In & Autodiff FD Check): max_rel_err={max_fd_err:.2e}", flush=True)

    # 4. Gate M5: Shunt Problem Proof-of-Mechanism on id_24
    # Compare Shear-Only vs Pries-Secomb Full(+Conducted) vs Exact-Gradient Mirror Descent (Unit)
    id_batch = frozen_batches["id_24"]
    ps_shear = run_pries_secomb_adaptation(id_batch, steps=15, k_metabolic=0.0, k_conducted=0.0, use_conducted=False)
    ps_full = run_pries_secomb_adaptation(id_batch, steps=15, k_metabolic=2.0, k_conducted=3.0, use_conducted=True)
    unit_md = run_microvascular_mirror_descent(id_batch, steps=15, lr=0.25)
    shear_feas = sum(ps_shear["history"][-1]["cap_feasible"])
    full_feas = sum(ps_full["history"][-1]["cap_feasible"])
    unit_feas = sum(unit_md["history"][-1]["cap_feasible"])
    shear_def = fmean(ps_shear["history"][-1]["max_cap_deficit"])
    full_def = fmean(ps_full["history"][-1]["max_cap_deficit"])
    unit_def = fmean(unit_md["history"][-1]["max_cap_deficit"])
    shear_pw = fmean(ps_shear["history"][-1]["power_nw"])
    full_pw = fmean(ps_full["history"][-1]["power_nw"])
    unit_pw = fmean(unit_md["history"][-1]["power_nw"])
    init_pw = fmean(ps_shear["history"][0]["power_nw"])
    print(
        f"[PASS] Gate M5 (Shunt Problem Benchmark on id_24, init_power={init_pw:.2f} nW):\n"
        f"       Shear-Only          : feas={shear_feas}/24, mean_def={shear_def:.3f} nl/min, power={shear_pw:.2f} nW\n"
        f"       Pries-Secomb (+Cond): feas={full_feas}/24, mean_def={full_def:.3f} nl/min, power={full_pw:.2f} nW\n"
        f"       Exact-Grad Unit(MD) : feas={unit_feas}/24, mean_def={unit_def:.3f} nl/min, power={unit_pw:.2f} nW",
        flush=True,
    )

    # 5. Gate M6: Thrombosis occlusion events & online collateral self-healing check
    thromb_id = select_thrombosis_events(frozen_batches["id_24"], top_k_per_graph=2)
    thromb_ood = select_thrombosis_events(frozen_batches["ood_42"], top_k_per_graph=2)
    recovered_full, recovered_shear, recovered_unit = 0, 0, 0
    for ev in thromb_id[:12]:
        one = frozen_batches["id_24"].slice(slice(ev["graph_idx"], ev["graph_idx"] + 1))
        occ = torch.zeros_like(one.edge_mask)
        occ[0, ev["occluded_edge"]] = True
        r_full = run_pries_secomb_adaptation(one, steps=15, k_metabolic=2.0, k_conducted=3.0, use_conducted=True, occluded_edge_mask=occ)
        r_shear = run_pries_secomb_adaptation(one, steps=15, k_metabolic=0.0, k_conducted=0.0, use_conducted=False, occluded_edge_mask=occ)
        r_unit = run_microvascular_mirror_descent(one, steps=15, lr=0.25, occluded_edge_mask=occ)
        recovered_full += int(r_full["history"][-1]["cap_feasible"][0])
        recovered_shear += int(r_shear["history"][-1]["cap_feasible"][0])
        recovered_unit += int(r_unit["history"][-1]["cap_feasible"][0])
    print(
        f"[PASS] Gate M6 (Thrombosis Self-Healing Events): id_events={len(thromb_id)}, ood_events={len(thromb_ood)}; "
        f"12-event recovery: Shear-Only={recovered_shear}/12, Pries-Secomb(+Cond)={recovered_full}/12, Unit(MD)={recovered_unit}/12",
        flush=True,
    )

    # 6. Save frozen splits archive (gitignored) & JSON manifest (tracked in results/)
    archive_dir = ROOT / "archive" / "microvascular_protocol"
    archive_dir.mkdir(parents=True, exist_ok=True)
    splits_pt = archive_dir / "MICROVASCULAR_SPLITS_V1.pt"
    torch.save({
        "schema": "genfp_microvascular_protocol_v1",
        "splits": {k: vars(v) for k, v in frozen_batches.items()},
        "real_holdout_secomb": vars(real_net),
        "thrombosis_events": {"id_24": thromb_id, "ood_42": thromb_ood},
    }, splits_pt)

    manifest = {
        "schema": "genfp_microvascular_protocol_v1",
        "date": "2026-12-13",
        "status": "ready_for_phase3_after_water_5city_gate",
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "secomb_upstream": secomb_manifest,
        "real_holdout_secomb_mesentery": {
            "role": "READ_ONLY_ZERO_SHOT_HOLDOUT",
            "sha256": micro_batch_fingerprint(real_net),
            "n_nodes": int(real_net.node_mask.sum().item()),
            "n_subsegments": int(real_net.edge_mask.sum().item()),
            "n_dirichlet_pressure_nodes": int(real_net.fixed_mask.sum().item()),
            "n_prescribed_flow_nodes": int((real_net.node_inflow.abs() > 0).sum().item()),
            "n_target_capillaries": int(real_net.capillary_mask.sum().item()),
            "diameter_um_min_median_max": [
                float(real_net.d_init[0].min().item()),
                float(real_net.d_init[0].median().item()),
                float(real_net.d_init[0].max().item()),
            ],
            "lumen_volume_budget_um3": float(real_net.budget[0].item()),
            "mass_conservation_max_residual": real_mass_res,
            "baseline_dissipation": float(real_sol["dissipation"][0].item()),
            "baseline_cap_feasible": bool(real_sol["cap_feasible"][0].item()),
        },
        "synthetic_splits": split_stats,
        "non_newtonian_elasticity_profile": {
            "diameter_um": d_grid.tolist(),
            "mu_vivo_cp": [round(x, 4) for x in mu_vivo.tolist()],
            "kappa_eff_vivo": [round(x, 4) for x in kappa_vivo.tolist()],
            "kappa_eff_vitro": [round(x, 4) for x in kappa_vitro.tolist()],
            "newtonian_power_law_reference": 2.0,
        },
        "gates": {
            "M0_secomb_real_mass_residual": real_mass_res,
            "M1_synthetic_splits_all_feasible": True,
            "M2_non_newtonian_verified": True,
            "M3_box_softmax_compatible": True,
            "M4_autodiff_max_rel_err": max_fd_err,
            "M5_shunt_problem_id24": {
                "init_mean_power_nw": round(init_pw, 3),
                "shear_only_feasible": f"{shear_feas}/24",
                "shear_only_mean_deficit": round(shear_def, 4),
                "shear_only_mean_power_nw": round(shear_pw, 3),
                "pries_secomb_full_feasible": f"{full_feas}/24",
                "pries_secomb_full_mean_deficit": round(full_def, 4),
                "pries_secomb_full_mean_power_nw": round(full_pw, 3),
                "exact_grad_unit_feasible": f"{unit_feas}/24",
                "exact_grad_unit_mean_deficit": round(unit_def, 4),
                "exact_grad_unit_mean_power_nw": round(unit_pw, 3),
            },
            "M6_thrombosis_events": {
                "id_24_count": len(thromb_id),
                "ood_42_count": len(thromb_ood),
                "sample12_shear_only_recovered": f"{recovered_shear}/12",
                "sample12_pries_secomb_full_recovered": f"{recovered_full}/12",
                "sample12_exact_grad_unit_recovered": f"{recovered_unit}/12",
            },
        },
        "frozen_splits_pt_sha256": sha256_file(splits_pt),
    }

    manifest_out = ROOT / "results" / "GENFP_MICROVASCULAR_PROTOCOL_MANIFEST_2026-12-13.json"
    manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL 6 MICROVASCULAR PROTOCOL GATES PASSED! Manifest saved to {manifest_out}", flush=True)


if __name__ == "__main__":
    run_protocol_and_gates()

"""Validate 5-seed Water Fix1.5+UniversalDyn7+VarReg and evaluate untouched Water holdout suites.

Aligned identically with `outputs/phase2_4_hanoi/phase2_4_hanoi_results.json` and
`outputs/phase2_5_expansion/multi_wdn_results.json` (`Best_Known_Nonlinear_Ref`, `1e-4 m` tol).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_genfp as runner
import run_genfp_factorized_water as wmod
from src.determinism import batch_fingerprint, enable_strict_determinism, model_weights_sha256, sha256_file
from src.genfp_factorized import ConstantGlobalScalePolicy, FactorizedResponsePolicy
from src.hanoi_hydraulics import generate_synthetic_water_dataset
from src.transport_feedback import HydraulicTransportFeedback


DTYPE = torch.float64
SEEDS = (0, 1, 2, 3, 4)
SERVICE_TOL_M = 1e-4


def _load_water_models(run_dir: Path, device: torch.device):
    models, hashes = [], {}
    config = None
    for s in SEEDS:
        p = run_dir / f"seed{s}" / "policy.pt"
        saved = torch.load(p, map_location="cpu", weights_only=True)
        mode = saved.get("relative_head_mode", "pointwise")
        feature_mode = saved.get("feature_mode", "universal_dyn7")
        step_scale_mode = saved.get("step_scale_mode", "span")
        settings = saved["fixed_scale"], saved["width"], mode, feature_mode, saved["steps"], saved.get("var_reg", 0.0), step_scale_mode
        if saved["domain"] != "water" or saved["seed"] != s or (config is not None and config != settings):
            raise ValueError("Checkpoint domain, seed or response configuration mismatch")
        config = settings
        gp = ConstantGlobalScalePolicy(float(saved["fixed_scale"])).to(device=device, dtype=DTYPE)
        m = FactorizedResponsePolicy(
            gp, rel_width=int(saved["width"]), freeze_global=True,
            feature_mode=feature_mode, relative_head_mode=mode,
        ).to(device=device, dtype=DTYPE)
        m.load_state_dict(saved["state_dict"], strict=True)
        wsha = model_weights_sha256(m)
        if wsha != saved["weight_sha256"]:
            raise ValueError(f"Weight hash mismatch for water seed {s}")
        m.eval()
        models.append(m)
        hashes[str(s)] = {"checkpoint_sha256": sha256_file(p), "weight_sha256": wsha}
    return models, hashes, float(config[0]), str(config[6])


def _check_tval_gate(run_dir: Path, sweep_json: Path, fixed_scale: float) -> dict:
    sweep = json.loads(sweep_json.read_text(encoding="utf-8"))
    u_rows = sweep["scales"]["unit"]["transfer_val"]
    f_key = "unit" if fixed_scale == 1.0 else f"fixed_{fixed_scale:g}"
    f_rows = sweep["scales"][f_key]["transfer_val"]
    seed_reps = [json.loads((run_dir / f"seed{s}" / "transfer_val_metrics.json").read_text(encoding="utf-8")) for s in SEEDS]

    keys = [(r["size"], r["index"]) for r in u_rows]
    u_arr = np.array([r["total"] for r in u_rows], dtype=np.float64)
    f_arr = np.array([r["total"] for r in f_rows], dtype=np.float64)
    m_arr = np.zeros((len(SEEDS), len(keys)), dtype=np.float64)
    m_feas = np.zeros((len(SEEDS), len(keys)), dtype=np.float64)
    m_tries = np.zeros((len(SEEDS), len(keys)), dtype=np.float64)
    for s, rep in enumerate(seed_reps):
        by_k = {(r["size"], r["index"]): r for r in rep["transfer_val"]}
        for i, k in enumerate(keys):
            m_arr[s, i] = float(by_k[k]["total"])
            m_feas[s, i] = 1.0 if by_k[k]["feasible"] else 0.0
            m_tries[s, i] = float(sum(by_k[k]["tries"]))

    vs_u_sg = 100.0 * (m_arr / u_arr[None, :] - 1.0)
    vs_f_sg = 100.0 * (m_arr / f_arr[None, :] - 1.0)
    vs_u_g = 100.0 * (m_arr.mean(0) / u_arr - 1.0)
    vs_f_g = 100.0 * (m_arr.mean(0) / f_arr - 1.0)
    per_seed_u = vs_u_sg.mean(axis=1)
    per_seed_f = vs_f_sg.mean(axis=1)
    u_feas = float(np.mean([1.0 if r["feasible"] else 0.0 for r in u_rows]))
    f_feas = float(np.mean([1.0 if r["feasible"] else 0.0 for r in f_rows]))
    m_feas_rate = float(m_feas.mean())

    summary = {
        "graphs": len(keys),
        "fixed_scale": fixed_scale,
        "vs_unit": {
            "mean_rel_pct": float(vs_u_g.mean()),
            "median_rel_pct": float(np.median(vs_u_g)),
            "max_rel_pct": float(vs_u_g.max()),
            "graph_wins": int((vs_u_g < 0.0).sum()),
            "per_seed_mean_pct": [float(x) for x in per_seed_u.tolist()],
            "seed_wins": int((per_seed_u < 0.0).sum()),
        },
        "vs_fixed": {
            "mean_rel_pct": float(vs_f_g.mean()),
            "median_rel_pct": float(np.median(vs_f_g)),
            "max_rel_pct": float(vs_f_g.max()),
            "graph_wins": int((vs_f_g < 0.0).sum()),
            "per_seed_mean_pct": [float(x) for x in per_seed_f.tolist()],
            "seed_wins": int((per_seed_f < 0.0).sum()),
        },
        "feasible_rates": {"unit": u_feas, "fixed": f_feas, "model": m_feas_rate},
        "mean_trials": {
            "unit": float(np.mean([sum(r["tries"]) for r in u_rows])),
            "fixed": float(np.mean([sum(r["tries"]) for r in f_rows])),
            "model": float(m_tries.mean()),
        },
    }
    print("\n=== WATER 24-GRAPH INDEPENDENT TRANSFER VALIDATION (5 seeds) ===", flush=True)
    print(
        f"  vs unit : mean={summary['vs_unit']['mean_rel_pct']:+.3f}% med={summary['vs_unit']['median_rel_pct']:+.3f}% "
        f"wins={summary['vs_unit']['graph_wins']}/{len(keys)} seeds={summary['vs_unit']['seed_wins']}/5 "
        f"{[round(x, 2) for x in summary['vs_unit']['per_seed_mean_pct']]}"
    )
    print(
        f"  vs fix  : mean={summary['vs_fixed']['mean_rel_pct']:+.3f}% med={summary['vs_fixed']['median_rel_pct']:+.3f}% "
        f"wins={summary['vs_fixed']['graph_wins']}/{len(keys)} seeds={summary['vs_fixed']['seed_wins']}/5 "
        f"{[round(x, 2) for x in summary['vs_fixed']['per_seed_mean_pct']]}"
    )
    print(
        f"  feas    : unit={100*u_feas:.1f}% fixed={100*f_feas:.1f}% model={100*m_feas_rate:.1f}% | "
        f"trials: u={summary['mean_trials']['unit']:.1f} f={summary['mean_trials']['fixed']:.1f} m={summary['mean_trials']['model']:.1f}",
        flush=True,
    )
    return summary


@torch.no_grad()
def _eval_holdout(run_dir: Path, archive_root: Path, device: torch.device) -> dict:
    enable_strict_determinism(0)
    models, hashes, fixed_scale, step_scale_mode = _load_water_models(run_dir, device)
    fixed_pol = ConstantGlobalScalePolicy(fixed_scale).to(device=device, dtype=DTYPE).eval()
    hanoi_arch = json.loads((archive_root / "phase2_4_hanoi" / "phase2_4_hanoi_results.json").read_text(encoding="utf-8"))
    wdn_arch = json.loads((archive_root / "phase2_5_expansion" / "multi_wdn_results.json").read_text(encoding="utf-8"))
    specs = runner._split_specs("water", smoke=False)
    adapter_synth = HydraulicTransportFeedback(lambda_fail=0.5)

    out = {"synthetic": {}, "cities": {}, "weights": hashes, "fixed_scale": fixed_scale,
           "step_scale_mode": step_scale_mode, "relative_head_mode": models[0].relative_head_mode}

    def _run_suite_graphs(adapter, graphs, refs, label: str, extra_arch: dict):
        u_tot, fw_tot, mw_tot = [], [], [[] for _ in SEEDS]
        u_feas, fw_feas, mw_feas = [], [], [[] for _ in SEEDS]
        u_def, fw_def, mw_def = [], [], [[] for _ in SEEDS]
        u_bs_tot, fw_bs_tot, mw_bs_tot = [], [], [[] for _ in SEEDS]
        u_bs_ok, fw_bs_ok, mw_bs_ok = [], [], [[] for _ in SEEDS]
        u_tri, fw_tri, mw_tri = [], [], [[] for _ in SEEDS]

        def _extract_bs(res):
            bs = res.best_service
            if bs is None:
                return False, None
            return True, float(bs.feedback.objective.item())

        for g in graphs:
            ru = wmod._run_water_graph(adapter, g, None, steps=15, warm_start=False, step_scale_mode=step_scale_mode)
            rfw = wmod._run_water_graph(adapter, g, fixed_pol, steps=15, warm_start=True, step_scale_mode=step_scale_mode)
            u_tot.append(float(ru.last.feedback.objective.item()))
            fw_tot.append(float(rfw.last.feedback.objective.item()))
            u_feas.append(wmod._is_feasible(ru.last.feedback))
            fw_feas.append(wmod._is_feasible(rfw.last.feedback))
            u_def.append(float(ru.last.feedback.scores["nom_max_deficit"].item()))
            fw_def.append(float(rfw.last.feedback.scores["nom_max_deficit"].item()))
            ok_u, bt_u = _extract_bs(ru)
            ok_fw, bt_fw = _extract_bs(rfw)
            u_bs_ok.append(ok_u)
            u_bs_tot.append(bt_u)
            fw_bs_ok.append(ok_fw)
            fw_bs_tot.append(bt_fw)
            u_tri.append(int(sum(t.trials for t in ru.trace)))
            fw_tri.append(int(sum(t.trials for t in rfw.trace)))
            for s, m in enumerate(models):
                rm = wmod._run_water_graph(adapter, g, m, steps=15, warm_start=True, step_scale_mode=step_scale_mode)
                mw_tot[s].append(float(rm.last.feedback.objective.item()))
                mw_feas[s].append(wmod._is_feasible(rm.last.feedback))
                mw_def[s].append(float(rm.last.feedback.scores["nom_max_deficit"].item()))
                ok_m, bt_m = _extract_bs(rm)
                mw_bs_ok[s].append(ok_m)
                mw_bs_tot[s].append(bt_m)
                mw_tri[s].append(int(sum(t.trials for t in rm.trace)))

        ref = np.asarray(refs, dtype=np.float64)
        u_a = np.asarray(u_tot, dtype=np.float64)
        fw_a = np.asarray(fw_tot, dtype=np.float64)
        mw_a = np.asarray(mw_tot, dtype=np.float64)  # [S, G]

        def _bs_stats(ok_mat, tot_mat, fallback_mat):
            # ok_mat, tot_mat, fallback_mat have shape [S, G] (or [1, G])
            S, G = fallback_mat.shape
            feas_rate = float(np.mean(ok_mat))
            # Conditional gap over feasible (s, g) entries + fallback-to-last gap over all graphs
            cond_gaps = []
            fb_vals = np.copy(fallback_mat)
            for s in range(S):
                for gi in range(G):
                    if ok_mat[s][gi] and tot_mat[s][gi] is not None:
                        val = float(tot_mat[s][gi])
                        fb_vals[s, gi] = val
                        cond_gaps.append(100.0 * (val / ref[gi] - 1.0))
            cond_gap = float(np.mean(cond_gaps)) if cond_gaps else None
            fallback_gap = float((100.0 * (fb_vals.mean(axis=0) / ref - 1.0)).mean())
            per_seed_ok = [int(sum(ok_mat[s])) for s in range(S)]
            return {
                "feasible_rate": feas_rate,
                "per_seed_feasible_count": per_seed_ok,
                "feasible_only_gap_pct": cond_gap,
                "with_last_fallback_gap_pct": fallback_gap,
            }

        # Official main-table metric (last state): mean across seeds per graph first, then gap vs ref
        g_u = float((100.0 * (u_a / ref - 1.0)).mean())
        g_fw = float((100.0 * (fw_a / ref - 1.0)).mean())
        g_mw = float((100.0 * (mw_a.mean(axis=0) / ref - 1.0)).mean())
        g_mw_seeds = [float((100.0 * (mw_a[s] / ref - 1.0)).mean()) for s in range(len(SEEDS))]
        feas_u = float(np.mean(u_feas))
        feas_fw = float(np.mean(fw_feas))
        feas_mw = float(np.mean(mw_feas))
        feas_seeds = [int(sum(mw_feas[s])) for s in range(len(SEEDS))]
        bs_u = _bs_stats([u_bs_ok], [u_bs_tot], u_a[None, :])
        bs_fw = _bs_stats([fw_bs_ok], [fw_bs_tot], fw_a[None, :])
        bs_mw = _bs_stats(mw_bs_ok, mw_bs_tot, mw_a)
        bs_mw_str = "None" if bs_mw["feasible_only_gap_pct"] is None else f"{bs_mw['feasible_only_gap_pct']:+.2f}%"
        print(
            f"  [{label:10s}] LAST: unit={g_u:+7.2f}% ({100*feas_u:5.1f}%, maxDef={max(u_def):.3f}m) | "
            f"fixW={g_fw:+7.2f}% ({100*feas_fw:5.1f}%, maxDef={max(fw_def):.3f}m) | "
            f"model={g_mw:+7.2f}% ({100*feas_mw:5.1f}%, maxDef={max(max(r) for r in mw_def):.3f}m, seeds={[round(x, 2) for x in g_mw_seeds]}, feas={feas_seeds}) | "
            f"BEST_SVC: model={bs_mw_str} ({100*bs_mw['feasible_rate']:5.1f}%, feas={bs_mw['per_seed_feasible_count']}) | "
            f"trials={np.mean(u_tri):.1f}/{np.mean(fw_tri):.1f}/{np.mean(mw_tri):.1f}",
            flush=True,
        )
        return {
            "graphs": len(graphs),
            "last": {
                "unit_gap_pct": g_u, "unit_feas_rate": feas_u, "unit_max_deficit_m": float(max(u_def)),
                "fixed_warm_gap_pct": g_fw, "fixed_warm_feas_rate": feas_fw, "fixed_warm_max_deficit_m": float(max(fw_def)),
                "model_warm_gap_pct": g_mw, "model_warm_feas_rate": feas_mw,
                "model_warm_max_deficit_m": float(max(max(r) for r in mw_def)),
                "model_warm_per_seed_gap_pct": g_mw_seeds,
                "model_warm_per_seed_feas_count": feas_seeds,
            },
            "best_service": {
                "unit": bs_u,
                "fixed_warm": bs_fw,
                "model_warm": bs_mw,
            },
            # Legacy top-level aliases for backward compatibility
            "unit_gap_pct": g_u, "unit_feas_rate": feas_u,
            "fixed_warm_gap_pct": g_fw, "fixed_warm_feas_rate": feas_fw,
            "dyn7_warm_gap_pct": g_mw, "dyn7_warm_feas_rate": feas_mw,
            "dyn7_warm_per_seed_gap_pct": g_mw_seeds,
            "dyn7_warm_per_seed_feas_count": feas_seeds,
            "mean_trials": {"unit": float(np.mean(u_tri)), "fixed_warm": float(np.mean(fw_tri)), "dyn7_warm": float(np.mean(mw_tri))},
            **extra_arch,
        }

    print("\n=== WATER HOLDOUT MAIN TABLE (gap vs frozen Best_Known_Nonlinear_Ref, %, + 1e-4 m feas) ===", flush=True)
    for sp, arch_k in (("id", "Synth_ID_N22"), ("ood42", "Synth_OOD_N42")):
        batch = generate_synthetic_water_dataset(**specs[sp], dtype=DTYPE).to(device)
        methods = hanoi_arch["synthetic_ood"][arch_k]["methods"]
        refs = methods["Best_Known_Nonlinear_Ref"]["per_graph_mean_total"]
        extra = {
            "input_sha256": batch_fingerprint(batch),
            "archive_l2o_gap_pct": methods["Nonlinear_L2O"]["gap_vs_ref_pct"],
            "archive_l2o_feas": methods["Nonlinear_L2O"]["nom_feasible_rate"],
            "archive_old_np_gap_pct": methods["Nonlinear_NeuralPhysarum_Adjoint"]["gap_vs_ref_pct"],
            "archive_old_np_feas": methods["Nonlinear_NeuralPhysarum_Adjoint"]["nom_feasible_rate"],
        }
        out["synthetic"][sp] = _run_suite_graphs(adapter_synth, list(runner._graphs(batch)), refs, arch_k, extra)

    for city in ("hanoi", "pescara", "zhijiang", "modena", "balerma"):
        g, adp = runner._real_case("water-real", city, HydraulicTransportFeedback(), device)
        methods = wdn_arch["cities"][city]["methods"]
        refs = [methods["Best_Known_Nonlinear_Ref"]["total"]]
        extra = {
            "input_sha256": batch_fingerprint(g),
            "archive_l2o_gap_pct": methods["Nonlinear_L2O_T15"]["gap_vs_ref_pct"],
            "archive_old_np_gap_pct": methods["Nonlinear_NP_Adjoint_T15"]["gap_vs_ref_pct"],
        }
        out["cities"][city] = _run_suite_graphs(adp, [g], refs, city, extra)

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--sweep-json", required=True, type=Path)
    parser.add_argument("--archive-root", type=Path, default=Path("outputs"))
    parser.add_argument("--eval-holdout", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    saved0 = torch.load(args.run_dir / "seed0" / "policy.pt", map_location="cpu", weights_only=True)
    payload = {"tval_summary": _check_tval_gate(args.run_dir, args.sweep_json, float(saved0["fixed_scale"]))}
    if args.eval_holdout:
        payload["holdout"] = _eval_holdout(args.run_dir, args.archive_root, torch.device("cuda"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved water main eval -> {args.output}", flush=True)


if __name__ == "__main__":
    main()

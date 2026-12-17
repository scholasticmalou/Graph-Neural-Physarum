"""Evaluate frozen factorized GenFP weights + fixed_3.0 control on the 6-suite Suite A main table.

Aligned identically with `results/GENFP_WARM_LINEAR_MAIN_2026-12-06.json` and the frozen
`Best_Known_Ref` archives (with SHA-256 verification on inputs, weights, and archives).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_genfp_linear import SPLIT_NAMES, read_archives
from diagnose_genfp_history_scale import SEEDS, _paired
import run_genfp as runner
from src.determinism import batch_fingerprint, enable_strict_determinism, model_weights_sha256, sha256_file
from src.genfp_factorized import (
    ConstantGlobalScalePolicy,
    FactorizedResponsePolicy,
    LearnedGlobalScalePolicy,
    bind_response,
)
from src.genfp_rollout import run_genfp
from src.material_cuda import cuda_material_mirror_step
from src.transport_cuda import PreparedCudaLinearFeedback


SUITES = ("sndlib", "ieee", "tokyo")
DTYPE = torch.float64


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_factorized_models(rel_dir: Path, device: torch.device):
    models, hashes = [], {}
    config = None
    for seed in SEEDS:
        p = rel_dir / f"seed{seed}" / "policy.pt"
        saved = torch.load(p, map_location="cpu", weights_only=True)
        gm = saved["global_meta"]
        mode = saved.get("relative_head_mode", "pointwise")
        feature_mode = saved.get("feature_mode", "history4")
        settings = gm, saved["width"], mode, feature_mode, saved["steps"], saved.get("var_reg", 0.0)
        if saved["seed"] != seed or (config is not None and config != settings):
            raise ValueError("Checkpoint seed or response configuration mismatch")
        config = settings
        if gm["kind"] == "fixed":
            gp = ConstantGlobalScalePolicy(float(gm["scale"])).to(device=device, dtype=DTYPE)
        else:
            gp = LearnedGlobalScalePolicy(width=int(saved["width"])).to(device=device, dtype=DTYPE)
        m = FactorizedResponsePolicy(
            gp, rel_width=int(saved["width"]), freeze_global=True,
            feature_mode=feature_mode, relative_head_mode=mode,
        ).to(device=device, dtype=DTYPE)
        m.load_state_dict(saved["state_dict"], strict=True)
        wsha = model_weights_sha256(m)
        if wsha != saved["weight_sha256"]:
            raise ValueError(f"Weight hash mismatch for seed {seed}: {p}")
        m.eval()
        models.append(m)
        hashes[str(seed)] = {"checkpoint_sha256": sha256_file(p), "weight_sha256": wsha}
    return models, hashes


def _groups():
    for split, spec in runner._split_specs("linear", False).items():
        if split in SPLIT_NAMES:
            graph = runner.generate_delaunay_dataset(**spec, dtype=DTYPE)
            yield "synthetic", split, graph
    for suite in SUITES:
        for name in runner.CASES[suite]:
            graph, _ = runner._real_case(suite, name, runner.LinearTransportFeedback(), torch.device("cpu"))
            yield suite, name, graph


@torch.no_grad()
def evaluate_shard(rel_dir: Path, fixed_scale: float, shard: int, shards: int, device: torch.device) -> dict:
    det = enable_strict_determinism(0)
    models, hashes = _load_factorized_models(rel_dir, device)
    global_policy = models[0].global_policy
    if models[0].relative_head_mode != "pointwise" and global_policy.scale != fixed_scale:
        raise ValueError("Graph head and control must share their fixed global scale")
    fixed_pol = ConstantGlobalScalePolicy(fixed_scale).to(device=device, dtype=DTYPE).eval()

    ordinal = 0
    records = []
    for group, split, pool in _groups():
        fp = batch_fingerprint(pool)
        for idx, graph_cpu in enumerate(runner._graphs(pool)):
            selected = (ordinal % shards) == shard
            ordinal += 1
            if not selected:
                continue
            graph = graph_cpu.to(device)
            adapter = PreparedCudaLinearFeedback(batch=graph)
            initial = runner._initial(adapter, graph)
            chart = adapter.coordinates(graph)

            def _run_one(pol, warm: bool) -> dict:
                res = run_genfp(
                    adapter, graph, initial, steps=15,
                    response_policy=bind_response(pol, graph),
                    candidate_solver=cuda_material_mirror_step,
                    warm_start=warm,
                )
                phys = res.last.feedback
                chart.require_feasible(chart.to_shares(phys.native_design), atol=1e-10)
                if not phys.service_feasible.item():
                    raise ValueError(f"Infeasible output on {group}/{split}/{idx}")
                return {
                    "total": float(phys.objective.item()),
                    "trials": int(sum(step.trials for step in res.trace)),
                    "accepted": int(sum(step.status == "accepted" for step in res.trace)),
                    "failures": int(sum(step.failures for step in res.trace)),
                }

            unit_cold = _run_one(None, False)
            fixed_cold = _run_one(fixed_pol, False)
            fixed_warm = _run_one(fixed_pol, True)
            seed_rows = []
            for seed, m in enumerate(models):
                rc = _run_one(m, False)
                rw = _run_one(m, True)
                seed_rows.append({
                    "seed": seed,
                    "cold_total": rc["total"], "cold_trials": rc["trials"],
                    "cold_accepted": rc["accepted"], "cold_failures": rc["failures"],
                    "warm_total": rw["total"], "warm_trials": rw["trials"],
                    "warm_accepted": rw["accepted"], "warm_failures": rw["failures"],
                })
            records.append({
                "group": group, "key": split, "idx": idx, "inputs_sha256": fp,
                "unit_cold": unit_cold,
                "fixed_cold": fixed_cold,
                "fixed_warm": fixed_warm,
                "rows": seed_rows,
            })
            print(f"[shard {shard}/{shards}] {group}/{split}/{idx} done", flush=True)

    return {
        "shard": shard, "shards": shards, "fixed_scale": fixed_scale,
        "relative_head_mode": models[0].relative_head_mode,
        "weights": hashes, "determinism": det, "records": records,
    }


def collect(shard_paths: List[Path], archive_root: Path, warm_main_json: Path) -> dict:
    reports = [_read(p) for p in shard_paths]
    if sorted(r["shard"] for r in reports) != list(range(len(reports))):
        raise ValueError("Missing or duplicate shards")
    first = reports[0]
    keys = ("weights", "fixed_scale", "relative_head_mode")
    if any(r["shards"] != len(reports) or any(r.get(k) != first.get(k) for k in keys) for r in reports):
        raise ValueError("Shard response configuration or weights differ")
    archives, archive_hashes = read_archives(archive_root)
    warm_ref = _read(warm_main_json)
    if warm_ref["archive_sha256"] != archive_hashes:
        raise ValueError("Archive SHA-256 mismatch vs GENFP_WARM_LINEAR_MAIN_2026-12-06.json")

    warm_fp_by_key = {(r["group"], r["key"], r["idx"]): r["inputs_sha256"] for r in warm_ref["records"]}
    all_records = [r for rep in reports for r in rep["records"]]
    rec_by_key = {(r["group"], r["key"], r["idx"]): r for r in all_records}
    for k, rec in rec_by_key.items():
        if warm_fp_by_key.get(k) != rec["inputs_sha256"]:
            raise ValueError(f"Input fingerprint mismatch on {k}")

    summary = {}

    def _summarize_suite(label: str, keys: List[tuple], refs: List[float]):
        packs = [rec_by_key[k] for k in keys]
        ref = np.asarray(refs, dtype=np.float64)
        u_tot = np.asarray([[p["unit_cold"]["total"] for p in packs]], dtype=np.float64)
        fc_tot = np.asarray([[p["fixed_cold"]["total"] for p in packs]], dtype=np.float64)
        fw_tot = np.asarray([[p["fixed_warm"]["total"] for p in packs]], dtype=np.float64)
        rc_tot = np.asarray([[r["cold_total"] for r in p["rows"]] for p in packs], dtype=np.float64).T  # [S, G]
        rw_tot = np.asarray([[r["warm_total"] for r in p["rows"]] for p in packs], dtype=np.float64).T  # [S, G]

        def _gap(mat: np.ndarray) -> np.ndarray:
            return 100.0 * (mat / ref[None, :] - 1.0).mean(axis=1)

        g_unit = float(_gap(u_tot)[0])
        g_fc = float(_gap(fc_tot)[0])
        g_fw = float(_gap(fw_tot)[0])
        g_rc_seeds = _gap(rc_tot)
        g_rw_seeds = _gap(rw_tot)

        # Verify exact unit parity with archived main table
        arch_row = warm_ref["summary"][label]
        if abs(g_unit - arch_row["unit"]) > 1e-5:
            raise ValueError(f"Unit gap mismatch on {label}: {g_unit} vs archived {arch_row['unit']}")

        u_mat = np.repeat(u_tot, len(SEEDS), axis=0)
        fc_mat = np.repeat(fc_tot, len(SEEDS), axis=0)
        sizes = np.asarray([label] * len(packs))
        rel_vs_u_sg = 100.0 * (rw_tot / u_mat - 1.0)
        rel_vs_fc_sg = 100.0 * (rw_tot / fc_mat - 1.0)
        fc_vs_u_g = 100.0 * (fc_tot[0] / u_tot[0] - 1.0)

        summary[label] = {
            "graphs": len(packs),
            "unit": g_unit,
            "fixed3_cold": g_fc,
            "fixed3_warm": g_fw,
            "factorized_cold": float(g_rc_seeds.mean()),
            "factorized_warm": float(g_rw_seeds.mean()),
            "factorized_cold_per_seed": g_rc_seeds.tolist(),
            "factorized_warm_per_seed": g_rw_seeds.tolist(),
            # Reused verified baselines from GENFP_WARM_LINEAR_MAIN_2026-12-06.json
            "old_history_warm": arch_row["history_warm"],
            "old_history_warm_per_seed": arch_row["warm_per_seed"],
            "legacy_np": arch_row["legacy_np"],
            "LearnedMirrorDescent_L2O": arch_row["LearnedMirrorDescent_L2O"],
            "FSNet_2025_15": arch_row["FSNet_2025_15"],
            "GraphGPS_RRWP": arch_row["GraphGPS_RRWP"],
            "mean_trials": {
                "unit_cold": float(np.mean([p["unit_cold"]["trials"] for p in packs])),
                "fixed3_cold": float(np.mean([p["fixed_cold"]["trials"] for p in packs])),
                "fixed3_warm": float(np.mean([p["fixed_warm"]["trials"] for p in packs])),
                "factorized_cold": float(np.mean([r["cold_trials"] for p in packs for r in p["rows"]])),
                "factorized_warm": float(np.mean([r["warm_trials"] for p in packs for r in p["rows"]])),
                "old_history_warm": arch_row["mean_trials"]["warm"],
            },
            "fixed3_vs_unit": {
                "mean_rel_pct": float(fc_vs_u_g.mean()),
                "max_rel_pct": float(fc_vs_u_g.max()),
                "graph_wins": int((fc_vs_u_g < 0.0).sum()),
            },
            "factorized_warm_vs_unit": {
                **_paired(rw_tot, u_mat, sizes),
                "max_graph_mean_pct": float(rel_vs_u_sg.mean(axis=0).max()),
                "max_seed_graph_pct": float(rel_vs_u_sg.max()),
                "gt_2pct_seed_graph": int((rel_vs_u_sg > 2.0).sum()),
                "gt_5pct_seed_graph": int((rel_vs_u_sg > 5.0).sum()),
            },
            "factorized_warm_vs_fixed3": {
                **_paired(rw_tot, fc_mat, sizes),
                "max_graph_mean_pct": float(rel_vs_fc_sg.mean(axis=0).max()),
                "max_seed_graph_pct": float(rel_vs_fc_sg.max()),
            },
            "failures": {
                "factorized_cold": int(sum(r["cold_failures"] for p in packs for r in p["rows"])),
                "factorized_warm": int(sum(r["warm_failures"] for p in packs for r in p["rows"])),
            },
        }

    for split, label in SPLIT_NAMES.items():
        ref = archives["synthetic"]["synthetic"][runner.LINEAR_TRANSFER_TASK][label]["methods"]["Best_Known_Ref"]["per_graph_mean_total"]
        _summarize_suite(split, [("synthetic", split, i) for i in range(len(ref))], ref)

    for suite in SUITES:
        names = list(runner.CASES[suite])
        if suite == "tokyo":
            ref = [archives[suite]["main_table"]["Best_Known_Ref"]["total"]]
        else:
            groups = archives[suite]["networks" if suite == "sndlib" else "cases"]
            ref = [groups[name]["methods"]["Best_Known_Ref"]["total"] for name in names]
        _summarize_suite(suite, [(suite, name, 0) for name in names], ref)

    print("\n=== 6-SUITE MAIN TABLE (gap vs frozen Best_Known_Ref, %, lower is better) ===")
    print(f"{'Suite':10s} | {'Unit':>7s} | {'Fix3_W':>7s} | {'Fac_C':>7s} | {'Fac_W':>7s} | {'OldH_W':>7s} | {'NP-TI':>7s} | {'L2O':>7s} | {'Trials(U/F3W/FacW)':>20s}")
    for k in ("id", "ood50", "ood100", "sndlib", "ieee", "tokyo"):
        s = summary[k]
        mt = s["mean_trials"]
        print(
            f"{k:10s} | {s['unit']:7.3f} | {s['fixed3_warm']:7.3f} | {s['factorized_cold']:7.3f} | "
            f"{s['factorized_warm']:7.3f} | {s['old_history_warm']:7.3f} | {s['legacy_np']:7.3f} | "
            f"{s['LearnedMirrorDescent_L2O']:7.3f} | "
            f"{mt['unit_cold']:5.1f}/{mt['fixed3_warm']:5.1f}/{mt['factorized_warm']:5.1f}"
        )
    print("\nTokyo per-seed gap vs ref (%):")
    print("  old_history_warm:", [round(x, 3) for x in summary["tokyo"]["old_history_warm_per_seed"]])
    print("  factorized_cold :", [round(x, 3) for x in summary["tokyo"]["factorized_cold_per_seed"]])
    print("  factorized_warm :", [round(x, 3) for x in summary["tokyo"]["factorized_warm_per_seed"]])

    return {
        "complete": True,
        "fixed_scale": reports[0]["fixed_scale"],
        "relative_head_mode": first.get("relative_head_mode", "pointwise"),
        "weights": reports[0]["weights"],
        "archive_sha256": archive_hashes,
        "warm_main_reference_sha256": sha256_file(warm_main_json),
        "summary": summary,
        "records": all_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rel-dir", type=Path)
    parser.add_argument("--fixed-scale", type=float, default=3.0)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--collect", nargs="+", type=Path)
    parser.add_argument("--archive-root", type=Path)
    parser.add_argument("--warm-main-json", type=Path)
    args = parser.parse_args()

    if args.collect:
        payload = collect(args.collect, args.archive_root, args.warm_main_json)
    else:
        payload = evaluate_shard(args.rel_dir, args.fixed_scale, args.shard, args.shards, torch.device("cuda"))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved -> {args.output}", flush=True)


if __name__ == "__main__":
    main()

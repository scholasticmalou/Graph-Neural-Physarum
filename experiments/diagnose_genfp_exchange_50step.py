"""50-step single-trajectory equilibrium diagnostic for Exchange-Law GenFP (exact same 48 graphs & residual)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import diagnose_genfp_equilibrium_50step as eq50
import run_genfp as runner
import run_genfp_factorized as fac
from src.determinism import enable_strict_determinism, model_weights_sha256
from src.genfp_exchange import ExchangeStrengthGNN, material_exchange_step
from src.genfp_rollout import Backtracking
from src.transport_feedback import LinearTransportFeedback


DTYPE = torch.float64


@torch.no_grad()
def _rollout_exchange_50(adapter, graph, model: ExchangeStrengthGNN | None, *, alpha_0: float, steps: int, warm_start: bool):
    chart = adapter.coordinates(graph)
    atol = 1e-10
    shares = runner._initial(adapter, graph)
    fb = adapter.evaluate_for_update(shares, graph, material_atol=atol)
    init_obj = float(fb.objective.item())
    init_exch = eq50.compute_exchange_residual(chart, shares, fb)
    mask = chart.edge_mask[0]
    valid_idx = torch.nonzero(mask, as_tuple=False).flatten()
    policy = None if model is None else model.bind_rollout(graph)
    bt = Backtracking()

    start_level = 0
    cum_trials = 0
    cum_l1 = 0.0
    failures = 0
    accepted_steps = 0
    terminal_status = "accepted"
    checkpoints = {}

    for k in range(1, steps + 1):
        g, left = fb.share_benefit, fb.left_share_benefit
        g_max = (g if left is None else left)[chart.edge_mask].max().item()
        span = g_max - g[chart.edge_mask].min().item()
        eta0 = bt.initial_scale / span if span > 1e-15 else bt.initial_scale

        if policy is None:
            x_v = shares[0].double()[valid_idx]
            W = alpha_0 * (x_v[:, None] * x_v[None, :])
            W.fill_diagonal_(0.0)
        else:
            W = policy(chart, shares, fb)

        status = "exhausted"
        step_trials = 0
        step_l1 = 0.0
        step_linf = 0.0
        for i in range(start_level, bt.max_trials):
            step_trials = i + 1 - start_level
            eta = eta0 * (bt.shrink ** i)
            try:
                cand = material_exchange_step(chart, shares, g, W, left_share_benefit=left, eta=eta, input_atol=atol)
                y = cand.shares
                if (y - shares).abs().max().item() <= 2e-12:
                    status = "stationary"
                    break
                ev = adapter.evaluate_for_update(y, graph, material_atol=atol)
            except Exception:
                failures += 1
                continue
            delta = chart.to_shares(ev.native_design) - chart.to_shares(fb.native_design)
            gain = fb.directional_gain(delta).item()
            old, new = fb.objective.item(), ev.objective.item()
            if gain > 0.0 and new < old and new <= old - bt.armijo * gain:
                diff = (y - shares)[chart.edge_mask].abs()
                step_l1 = float(diff.sum().item())
                step_linf = float(diff.max().item())
                shares, fb = y, ev
                status = "accepted"
                accepted_steps += 1
                if warm_start:
                    start_level = max(0, i - 1)
                break
        cum_trials += step_trials
        cum_l1 += step_l1
        terminal_status = status

        if k in eq50.CHECKPOINTS:
            ex = eq50.compute_exchange_residual(chart, shares, fb)
            regime = "near_equilibrium" if ex["norm_g"] <= eq50.NEAR_EQ_NORM_TOL else ("backtracking_stopped" if status != "accepted" else "budget_full_imbalanced")
            stalled = bool(step_l1 < eq50.STALL_L1_TOL and ex["norm_g"] > eq50.STALL_HIGH_EXCH_TOL)
            checkpoints[str(k)] = {
                "actual_step": accepted_steps,
                "objective": float(fb.objective.item()),
                "step_l1": step_l1,
                "step_linf": step_linf,
                "cum_l1": cum_l1,
                "cum_trials": cum_trials,
                "service_feasible": True,
                "nom_max_deficit": 0.0,
                "exch_raw": ex["raw"],
                "exch_norm_g": ex["norm_g"],
                "exch_rel_J": ex["rel_J"],
                "regime": regime,
                "stalled_high_imbalance": stalled,
            }
        if status != "accepted":
            # Fill remaining checkpoints with frozen state
            ex = eq50.compute_exchange_residual(chart, shares, fb)
            regime = "near_equilibrium" if ex["norm_g"] <= eq50.NEAR_EQ_NORM_TOL else "backtracking_stopped"
            stalled = bool(ex["norm_g"] > eq50.STALL_HIGH_EXCH_TOL)
            for rem in eq50.CHECKPOINTS:
                if rem > k and str(rem) not in checkpoints:
                    checkpoints[str(rem)] = {
                        "actual_step": accepted_steps,
                        "objective": float(fb.objective.item()),
                        "step_l1": 0.0,
                        "step_linf": 0.0,
                        "cum_l1": cum_l1,
                        "cum_trials": cum_trials,
                        "service_feasible": True,
                        "nom_max_deficit": 0.0,
                        "exch_raw": ex["raw"],
                        "exch_norm_g": ex["norm_g"],
                        "exch_rel_J": ex["rel_J"],
                        "regime": regime,
                        "stalled_high_imbalance": stalled,
                    }
            break

    return {
        "accepted_steps": accepted_steps,
        "terminal_status": terminal_status,
        "total_trials": cum_trials,
        "failures": failures,
        "initial_objective": init_obj,
        "initial_exch_norm_g": init_exch["norm_g"],
        "checkpoints": checkpoints,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gnn-dir", type=Path, required=True)
    parser.add_argument("--unit-eq50-json", type=Path, required=True)
    parser.add_argument("--alpha0", type=float, default=1.5)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    det = enable_strict_determinism(0)
    device = torch.device(args.device)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    items = fac._load_transfer_val_items(device)
    adapter = LinearTransportFeedback(gamma=0.5, lambda_fail=0.5)

    ref_eq = json.loads(args.unit_eq50_json.read_text(encoding="utf-8"))
    unit_rows = ref_eq["rows"]["unit"]

    all_rows = {"unit": unit_rows, "exchange_ref": [], "exchange_gnn": []}
    for it in items:
        r = _rollout_exchange_50(adapter, it["graph"], None, alpha_0=args.alpha0, steps=args.steps, warm_start=True)
        r.update(seed=-1, stratum=it["density"], size=it["size"], index=it["index"], inputs_sha256=it["inputs_sha256"])
        all_rows["exchange_ref"].append(r)
    print("  exchange_ref done", flush=True)

    for s in seeds:
        saved = torch.load(args.gnn_dir / f"seed{s}" / "policy.pt", map_location="cpu", weights_only=True)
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
        for it in items:
            r = _rollout_exchange_50(adapter, it["graph"], model, alpha_0=model.alpha_0, steps=args.steps, warm_start=True)
            r.update(seed=s, stratum=it["density"], size=it["size"], index=it["index"], inputs_sha256=it["inputs_sha256"])
            all_rows["exchange_gnn"].append(r)
        print(f"  exchange_gnn seed {s} done", flush=True)

    summary = {m: eq50._summarize_method(all_rows[m], unit_rows) for m in ("exchange_ref", "exchange_gnn")}

    for m in ("exchange_ref", "exchange_gnn"):
        print(f"\n[{m}] (all 48 graphs)")
        for k in eq50.CHECKPOINTS:
            s = summary[m]["all"][str(k)]
            rc = s["regime_counts"]
            print(
                f"  step {k:2d}: vs_u(k)={s['mean_rel_vs_unit_k_pct']:+.3f}% vs_u(15)={s['mean_rel_vs_unit_15_pct']:+.3f}% | "
                f"med_L1={s['median_step_l1']:.2e} tri={s['mean_cum_trials']:5.1f} | "
                f"med_exch(g/J)={s['median_exch_norm_g']:.3f}/{s['median_exch_rel_J']:.3f} P90={s['p90_exch_norm_g']:.3f} | "
                f"eq/full/stop={rc['near_equilibrium']}/{rc['budget_full_imbalanced']}/{rc['backtracking_stopped']} "
                f"stall={s['stalled_high_imbalance_count']}/{s['total_trajectories']}"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"schema": "genfp_exchange_eq50_v1", "determinism": det, "summary": summary, "rows": all_rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()

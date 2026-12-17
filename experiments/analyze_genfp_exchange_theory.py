"""Measure the GenFP exchange identity on shared physical states."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run_genfp_priority_ranking import ANCHORS, LIMIT, chart_priority
from experiments.run_genfp_response_exchange import _chart, _load_data, _read_references, _write_json
from experiments.run_neural_physarum_v2 import TASK
from experiments.run_neural_physarum_v2 import _score, _score_components, _write_json as write_json
from src.determinism import enable_strict_determinism, sha256_file, batch_fingerprint
from src.genfp_response_exchange import ResponseExchange, exchange_material
from src.neural_physarum_v2 import ClassicalPhysarum, rollout
from src.physical_observables import observe, prepare_topology


POLICIES = ("ranking", "fixed", "closed_loop", "exact_gradient")


def score_value(shares, graph, chart):
    nominal, fault, _ = _score_components(shares, graph, chart)
    return 0.5 * (nominal + fault)


def exchange_diagnostics(x, priority, chart, gradient):
    priority = chart_priority(priority, chart.edge_mask)
    fraction = torch.ones(x.shape[0], dtype=x.dtype, device=x.device)
    step = exchange_material(x, priority, fraction, chart, limit=LIMIT)
    gain = -gradient
    difference = gain.unsqueeze(-2) - gain.unsqueeze(-1)
    predicted = priority.unsqueeze(-2) - priority.unsqueeze(-1)
    ledger = step.transfers
    delta = step.shares - x
    return step, {
        "proposal_value": (ledger * difference).sum().item(),
        "predicted_priority_value": (ledger * predicted).sum().item(),
        "wrong_way_volume": (ledger * (difference <= 0)).sum().item(),
        "total_volume": ledger.sum().item(),
        "net_turnover": (0.5 * delta.abs().sum()).item(),
        "delta_norm_sq": delta.square().sum().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=range(5))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    provenance = enable_strict_determinism(args.seed)
    device = torch.device(args.device)
    data = _load_data(device)
    _read_references(data["train"], args.references)
    models = {}
    sources = {
        "ranking": args.prior / "rank" / f"seed{args.seed}" / "summary.pt",
        "fixed": args.run / f"seed{args.seed}" / "fixed.pt",
        "closed_loop": args.run / f"seed{args.seed}" / "closed_loop.pt",
    }
    for name, path in sources.items():
        saved = torch.load(path, weights_only=True, map_location=device)
        model = ResponseExchange("summary", width=saved["width"]).to(device)
        model.load_state_dict(saved["state_dict"])
        model.eval()
        models[name] = model

    args.out_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for split in ("regression_48", "fresh_iid_48"):
        for item in data[split]:
            graph = item["graph"]
            digest = batch_fingerprint(graph)
            if digest != item["inputs_sha256"]:
                raise ValueError("Evaluation graph fingerprint mismatch")
            chart, topology = _chart(graph), prepare_topology(graph)
            physarum = ClassicalPhysarum(alpha=1.0, mu=0.2, perturb=True)
            reference = rollout(physarum, chart, graph, steps=ANCHORS[-1], topology=topology)
            for anchor in ANCHORS:
                x = reference.shares[anchor].detach()
                with torch.enable_grad():
                    state = x.clone().requires_grad_(True)
                    objective, _ = _score(state, graph, chart)
                    gradient, = torch.autograd.grad(objective.log().sum(), state)
                fields = observe(x, chart, graph, topology, perturb=True,
                                 encoding="bounded", response_events=True)
                state_score = objective.detach().item()
                for name in POLICIES:
                    if name == "exact_gradient":
                        priority = -gradient.detach()
                    else:
                        priority, _ = models[name](fields, topology)
                    step, ledger = exchange_diagnostics(x, priority, chart, gradient.detach())
                    next_score = score_value(step.shares, graph, chart)
                    exact_linear_delta = -ledger["proposal_value"]
                    gradient_dot_delta = (gradient.detach() * (step.shares - x)).sum().item()
                    identity_residual = gradient_dot_delta - exact_linear_delta
                    if abs(identity_residual) > 1e-10 * max(1.0, abs(exact_linear_delta)):
                        raise ArithmeticError("Exchange ledger disagrees with the directional derivative")
                    learned_linear_delta = -ledger["predicted_priority_value"]
                    curvature = next_score.item() - state_score - gradient_dot_delta
                    row = {
                        "seed": args.seed, "split": split, "density": item["density"],
                        "index": item["index"], "anchor": anchor, "policy": name,
                        "inputs_sha256": digest, "state_objective": state_score,
                        "next_objective": next_score.item(), "objective_delta": next_score.item() - state_score,
                        "exact_linear_delta": exact_linear_delta, "predicted_linear_delta": learned_linear_delta,
                        "gradient_dot_delta": gradient_dot_delta, "identity_residual": identity_residual,
                        "priority_linear_error": learned_linear_delta - exact_linear_delta,
                        "finite_step_remainder": curvature,
                        "remainder_per_half_delta_norm_sq":
                            curvature / (0.5 * ledger["delta_norm_sq"])
                            if ledger["delta_norm_sq"] > 1e-30 else None,
                        **ledger,
                    }
                    rows.append(row)
            if len(rows) % 72 == 0:
                print(f"{split} seed={args.seed}: {len(rows)} anchors", flush=True)
    payload = {
        "seed": args.seed, "task": TASK, "limit": LIMIT, "anchors": ANCHORS,
        "torch": torch.__version__, "device": str(device), "provenance": provenance,
        "model_sha256": {k: sha256_file(v) for k,v in sources.items()},
        "split_sha256": {k: batch_fingerprint(data[k]) for k in ("train","selection")},
        "source_sha256": {k: sha256_file(Path(k)) for k in (
            "experiments/analyze_genfp_exchange_theory.py", "src/genfp_response_exchange.py",
            "src/physical_observables.py", "src/physics.py",
        )},
        "rows": rows,
    }
    write_json(args.out_dir / "theory_rows.json", payload)


if __name__ == "__main__":
    main()

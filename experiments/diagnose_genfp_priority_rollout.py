"""Switch the learned trajectory to the scoring gradient at T5, for diagnosis only."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run_genfp_priority_ranking import LIMIT, FixedLimitPolicy, chart_priority
from experiments.run_neural_physarum_v2 import _chart, _load_data, _score, _write_json
from src.determinism import batch_fingerprint, enable_strict_determinism
from src.genfp_response_exchange import ResponseExchange, exchange_material, rollout_response_exchange
from src.physical_observables import prepare_topology


def diagnose(item, policy):
    graph = item["graph"]
    chart, topology = _chart(graph), prepare_topology(graph)
    with torch.no_grad():
        path = rollout_response_exchange(policy, chart, graph, topology=topology, steps=15, limit=LIMIT)
        learned_scores = [_score(path.shares[t], graph, chart)[0].item() for t in (5, 15)]
    x = path.shares[5]
    steps = []
    for t in range(5, 15):
        follow = path.shares[t].clone().requires_grad_(True)
        learned_objective, _ = _score(follow, graph, chart)
        gradient, = torch.autograd.grad(learned_objective.log().sum(), follow)
        ledger = path.steps[t].transfers
        gain = -gradient.flatten()
        gain_difference = gain[None, :] - gain[:, None]
        moved = ledger.sum()
        bad = (ledger * (gain_difference < 0)).sum()
        step_obj = _score(path.shares[t + 1], graph, chart)[0]
        linear_term = -(ledger[0] * gain_difference).sum().item()
        actual_log_change = (step_obj.log() - learned_objective.detach().log()).item()
        steps.append({"t": t, "transfer": moved.item(), "wrong_way_transfer": bad.item(),
                      "linear_log_change": linear_term, "actual_log_change": actual_log_change})

        frozen = x.clone().requires_grad_(True)
        objective, _ = _score(frozen, graph, chart)
        gradient, = torch.autograd.grad(objective.log().sum(), frozen)
        with torch.no_grad():
            priority = chart_priority(-gradient, graph.edge_mask)
            x = exchange_material(x, priority, x.new_ones(1), chart, limit=LIMIT).shares
    final, _ = _score(x, graph, chart)
    return {"inputs_sha256": batch_fingerprint(graph), "density": item["density"],
            "learned_t5": learned_scores[0], "learned_t15": learned_scores[1],
            "oracle_from_learned_t5_to_t15": final.item(), "steps": steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    enable_strict_determinism(0)
    device = torch.device(args.device)
    # Take every other graph within each density group of the existing development split.
    groups = {density: [] for density in ("dense", "sparse")}
    for item in _load_data(device)["fresh_iid_48"]:
        groups[item["density"]].append(item)
    picked = [item for group in groups.values() for item in group[::2]]
    results = []
    for seed in range(5):
        path = args.run_dir / f"seed{seed}" / "summary.pt"
        saved = torch.load(path, map_location=device, weights_only=True)
        model = ResponseExchange("summary", width=saved["width"]).to(device)
        model.load_state_dict(saved["state_dict"])
        model.eval()
        results.extend({"seed": seed, **diagnose(item, FixedLimitPolicy(model))} for item in picked)
        print(f"Completed seed {seed}", flush=True)
    _write_json(args.run_dir / "switch_at_t5.json", results)


if __name__ == "__main__":
    main()

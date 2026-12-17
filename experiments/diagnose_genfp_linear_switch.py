"""Frozen Stage L: demand switch, retained/reset GRU, and warm Unit under common caps."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch

from run_neural_physarum_v2 import TASK, _chart, _score, _score_components
from src import transport_feedback
from src.box_softmax import box_softmax
from src.datasets import generate_delaunay_dataset, recommended_fullcover_scenarios
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file
from src.genfp_rollout import run_genfp
from src.material_update import material_mirror_step
from src.neural_physarum_v2 import NeuralPhysarumV2, rollout, uniform_native_shares
from src.physical_observables import observe, prepare_topology
from src.transport_feedback import LinearTransportFeedback


PREFIX, SLOTS, MATERIAL, IMPROVEMENT = 15, 9, .25, .05
SPECS = ((20, 63120), (40, 63140))
WEIGHTS = (
    "a3dc95df44d67dd28dc60e2bfa1fec8af4f52eada4e29c5ff5178bc691659e5a",
    "531214b30cd47f72783dd9609e7d848c3676690bdb543f1d7a7ff8a47b7b73a4",
)
ADAPTER = LinearTransportFeedback(gamma=TASK["gamma"], lambda_fail=TASK["lambda_fail"],
                                  d_fail_ratio=TASK["fault_ratio"], failure_mode=TASK["fault"],
                                  weighting=TASK["fault_weighting"])


def load_model(path, seed):
    run = path / f"seed{seed}"
    weights = run / "rung3" / "best.pt"
    protocol = json.loads((run / "protocol.json").read_text(encoding="utf-8"))
    digest = sha256_file(weights)
    if digest != WEIGHTS[seed] or digest != protocol["models"]["3"]["checkpoint_sha256"] or protocol["task"] != TASK:
        raise ValueError("Mismatched frozen sparse checkpoint or task")
    meta = torch.load(weights, weights_only=True, map_location="cpu")
    if meta["seed"] != seed or meta["rung"] != 3 or meta.get("pointwise_gru", False):
        raise ValueError("Expected the sparse-mix GNN-GRU")
    model = NeuralPhysarumV2(3, width=meta["width"], max_action=meta["max_action"],
                            observation_encoding=meta.get("observation_encoding", "legacy"),
                            detach_physics_obs=meta["detach_physics_obs"]).double().eval()
    model.load_state_dict(meta["state_dict"], strict=True)
    return model


def switch_demands(graph):
    order = graph.coords[0, :, 0].argsort()
    idx = torch.arange(graph.demands.size(1))
    idx[order[:2]], idx[order[-2:]] = order[-2:], order[:2]
    new = graph.demands[:, idx, :]
    if not torch.equal(idx[idx], torch.arange(idx.numel())) or torch.equal(new, graph.demands):
        raise ValueError("Expected a nontrivial involutive spatial relocation")
    for func in (lambda y: y.sum(1), lambda y: y.clamp_min(0).sum(1), lambda y: y.abs().sum(1)):
        torch.testing.assert_close(func(new), func(graph.demands), atol=1e-13, rtol=1e-13)
    return replace(graph, demands=new), idx.tolist()


def move(x, y):
    return float((y - x).abs().sum() / 2.)


def cap(x, y, remaining):
    d = move(x, y)
    return y if d <= remaining else x + (remaining / d) * (y - x)


def fields(model, chart, topo, g, x):
    return observe(x, chart, g, topo, perturb=model.uses_perturbation, encoding=model.observation_encoding)


def propose(model, chart, topo, x, x0, hidden, obs):
    action, after = model(obs, topo, hidden, chart, x, x0)
    return box_softmax(torch.where(topo.edge_mask, x, 1.).log() + action, chart), after, action


def check_score(x, g, chart):
    value, fallback = _score(x, g, chart)
    if fallback:
        raise ValueError("Direct N-1 fallbacks require a different solve budget")
    return float(value)


def prefix(model, chart, topo, old):
    x = x0 = uniform_native_shares(chart)
    hidden = None
    replay = rollout(model, chart, old, steps=PREFIX, topology=topo)
    for i in range(PREFIX):
        x, hidden, action = propose(model, chart, topo, x, x0, hidden, fields(model, chart, topo, old, x))
        torch.testing.assert_close(x, replay.shares[i+1], atol=0, rtol=0)
        torch.testing.assert_close(action, replay.actions[i], atol=0, rtol=0)
    if hidden is None or not torch.any(hidden != 0.):
        raise ValueError("GRU history was not retained")
    return x0, x, hidden


def pad(values):
    if not values or len(values) > SLOTS:
        raise ValueError("Invalid evaluation clock")
    return values + [values[-1]] * (SLOTS - len(values))


def delivery(costs, evaluations, relocated, states):
    curve = pad(costs)
    target = (1. - IMPROVEMENT) * curve[0]
    found = next((i + 1 for i in range(len(costs)) if max(curve[i:]) <= target), None)
    return {"cost": curve, "evaluations": evaluations, "material": relocated, "states": states,
            "sustained_5pct_eval": found, "cumulative_excess": sum(v / curve[0] - 1. for v in curve)}


def np_continue(model, chart, topo, g, x0, start, hidden, obs0, cost0, remaining=MATERIAL):
    x, relocated = start, 0.
    costs, states = [cost0], [x.flatten().tolist()]
    observations = 0
    for step in range(SLOTS - 1):
        if remaining - relocated < 1e-12:
            break
        obs = obs0 if step == 0 else fields(model, chart, topo, g, x)
        observations += 1
        y, hidden, _ = propose(model, chart, topo, x, x0, hidden, obs)
        y = cap(x, y, remaining - relocated)
        chart.require_feasible(y, atol=1e-12)
        relocated += move(x, y)
        costs.append(check_score(y, g, chart))
        states.append(y.flatten().tolist())
        x = y
    if relocated > remaining + 1e-12:
        raise ValueError("Neural rollout overspent material")
    return delivery(costs, observations + 1, relocated, states)


class MeteredUnit:
    def __init__(self):
        self.cache = None
        self.observed = 0

    def coordinates(self, graph):
        return ADAPTER.coordinates(graph)

    def evaluate_for_update(self, x, graph, *, material_atol):
        if self.cache is not None and torch.equal(x, self.cache[0]):
            return self.cache[1]
        if self.observed >= SLOTS:
            raise ValueError("Unit attempted a state evaluation outside its budget")
        self.observed += 1
        return ADAPTER.evaluate_for_update(x, graph, material_atol=material_atol)


def unit_continue(graph, start, cost0):
    meter = MeteredUnit()
    x, relocated = start, 0.
    costs, states = [cost0], [x.flatten().tolist()]
    result = meter.evaluate_for_update(x, graph, material_atol=1e-10)
    if abs(float(result.objective) / cost0 - 1.) > 1e-8:
        raise ValueError("Unit and neural evaluation disagree at the shock")
    meter.cache = (x, result)
    while meter.observed < SLOTS and MATERIAL - relocated > 1e-12:
        prior = meter.observed

        def candidate(chart, state, benefit, **kwargs):
            if meter.observed >= SLOTS:
                # A stationary suggestion ends the inner search without rating a new trial.
                suggestion = material_mirror_step(chart, state, benefit, **kwargs)
                return replace(suggestion, shares=state)
            suggestion = material_mirror_step(chart, state, benefit, **kwargs)
            return replace(suggestion, shares=cap(state, suggestion.shares, MATERIAL - relocated))

        trial = run_genfp(meter, graph, x, steps=1, candidate_solver=candidate)
        y = trial.last.shares
        elapsed = meter.observed - prior
        if trial.trace[0].status != "accepted":
            costs += [costs[-1]] * elapsed
            break
        if elapsed < 1:
            raise ValueError("An accepted trial was never counted")
        costs += [costs[-1]] * (elapsed - 1) + [float(trial.last.feedback.objective)]
        relocated += move(x, y)
        x = y
        states.append(x.flatten().tolist())
        meter.cache = (x, trial.last.feedback)
    if relocated > MATERIAL + 1e-12 or len(costs) != meter.observed:
        raise ValueError("Unit budget mismatch")
    return delivery(costs, meter.observed, relocated, states)


def equal_move(x, proposals, graph, chart):
    amount = min(MATERIAL, *(move(x, y) for y in proposals.values()))
    scores = {}
    for name, proposal in proposals.items():
        y = cap(x, proposal, amount)
        if abs(move(x, y) - amount) > 1e-12:
            raise ValueError("Mismatched equal-move counterfactual")
        scores[name] = check_score(y, graph, chart)
    return amount, scores


def case(model, old, new):
    chart, topo = _chart(old), prepare_topology(old)
    x0, x, hidden = prefix(model, chart, topo, old)
    new_fields, old_fields = (fields(model, chart, topo, g, x) for g in (new, old))
    cost0 = check_score(x, new, chart)
    keep = np_continue(model, chart, topo, new, x0, x, hidden, new_fields, cost0)
    reset = np_continue(model, chart, topo, new, x0, x, None, new_fields, cost0)
    unit = unit_continue(new, x, cost0)
    stop = np_continue(model, chart, topo, new, x0, x, None, new_fields, cost0, remaining=0.)
    if stop["material"] != 0. or max(stop["cost"]) != cost0 or min(stop["cost"]) != cost0:
        raise ValueError("Zero movement control failed")
    a, eq = equal_move(x, {
        name: propose(model, chart, topo, x, x0, h, ob)[0]
        for name, h, ob in (("old_keep", hidden, old_fields), ("new_keep", hidden, new_fields),
                            ("old_reset", None, old_fields), ("new_reset", None, new_fields))
    }, new, chart)
    if not (keep["states"][0] == reset["states"][0] == unit["states"][0] == stop["states"][0]):
        raise ValueError("A coupled arm changed material at the switch")
    return {"old": batch_fingerprint(old), "new": batch_fingerprint(new), "keep": keep, "reset": reset,
            "unit": unit, "no_move": stop, "common_first_material": a, "common_first_costs": eq}


@torch.no_grad()
def run(checkpoints, out):
    torch.set_num_threads(1)
    enable_strict_determinism(11)
    models = tuple(load_model(checkpoints, s) for s in range(len(WEIGHTS)))
    objective = transport_feedback.compute_transfer_impedance_quantities

    def measured(*args, **kwargs):
        obj = objective(*args, **kwargs)
        if obj["direct_failure_solves"]:
            raise ValueError("Unit N-1 required an unmatched direct fallback")
        return obj

    rows = []
    start = time.perf_counter()
    for n, s in SPECS:
        dataset = generate_delaunay_dataset(8, n, n, regime=TASK["regime"], seed=s,
                                            num_scenarios=recommended_fullcover_scenarios(n), dtype=torch.float64)
        for i in range(dataset.batch_size):
            a = dataset.slice(slice(i, i+1))
            b, permutation = switch_demands(a)
            chart = _chart(a)
            x = uniform_native_shares(chart)
            twice = replace(a, demands=a.demands * 2)
            u = _score_components(x, a, chart)[0]
            v = _score_components(x, twice, chart)[0]
            torch.testing.assert_close(v, 4*u, rtol=1e-10, atol=1e-12)
            with patch.object(transport_feedback, "compute_transfer_impedance_quantities", side_effect=measured):
                for seed, model in enumerate(models):
                    for name, old, new in (("A_to_B", a, b), ("B_to_A", b, a)):
                        rows.append({"n": n, "index": i, "seed": seed, "direction": name,
                                     "permutation": permutation, **case(model, old, new)})
        print(f"N{n}: {len(rows)} total matched trajectories", flush=True)
    out.write_text(json.dumps({"rows": rows, "weight_sha256": WEIGHTS, "seconds": time.perf_counter()-start},
                              allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    opts = p.parse_args()
    run(opts.checkpoints, opts.out)

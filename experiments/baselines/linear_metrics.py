"""U15-C1. Score material candidates, not the optimizer's predicted consequences."""
from dataclasses import replace
import math

import networkx as nx
import numpy as np
import torch

from experiments.unification.budget_delivery import select

EPS = 1.e-8
WEIGHTS = (0., .25, .5, .75, 1.)


def bm_reference(graph, source, demand, budget):
    """Unit edges, one source, sum of conductances = budget, no box restrictions."""
    if (not math.isfinite(budget) or budget <= 0 or graph.is_directed() or
            source not in graph or source in demand or not demand or
            any(not math.isfinite(v) or v < 0 for v in demand.values())):
        raise ValueError("Invalid single-source BM design")
    dist = nx.single_source_shortest_path_length(graph, source)
    if not demand.keys() <= dist.keys() or sum(demand.values()) == 0:
        raise ValueError("No reachable positive demand")
    return sum(d * dist[i] for i, d in demand.items()) ** 2 / budget


def power_lower_bound(linear):
    """Separate fixed potentials and free injections; relax the material budget."""
    chart, top = linear.chart, linear.top
    if chart.native_max is None:
        raise ValueError("This bound requires finite conductance limits")
    incidence = top.full_incidence(torch.float64)
    free = incidence * top.free[:, None]
    base = (incidence @ linear.base[..., None]).squeeze(-1)
    j = linear.loads.masked_fill(~top.free, 0.)

    def energy(native, bias, loads):
        k = native / chart.lengths.masked_fill(~top.edge_mask, 1.) * top.edge_mask
        mat = free.mT @ (k[..., None] * free) + torch.diag_embed((~top.free).double())
        rhs = loads - (free.mT @ (k * bias)[..., None]).squeeze(-1)
        drop = bias + (free @ torch.linalg.solve(mat, rhs[..., None])).squeeze(-1)
        return (k * drop.square()).sum(-1)

    return energy(chart.native_min, base, 0 * j) + energy(chart.native_max, 0 * base, j)


def flow_distribution(q):
    directed = torch.cat((q.clamp_min(0), (-q).clamp_min(0)), dim=-1)
    total = directed.sum(-1, keepdim=True)
    if not (total > 0).all():
        raise ValueError("No directed flow to normalize")
    return directed / total


def tv(x, y):
    return .5 * (x - y).abs().sum(-1)


@torch.no_grad()
def replay(linear, task, candidates, accepted, guard=None):
    """[paid trial, graph, edge] in CPU FP64. Only the scorer can see the paired guard."""
    x0 = linear.initial
    if (candidates.ndim != 3 or candidates.shape[1:] != x0.shape or
            candidates.dtype != torch.float64 or len(candidates) == 0 or
            accepted.shape != candidates.shape[:2] or accepted.dtype != torch.bool or
            not accepted[0].all() or not torch.equal(candidates[0], x0)):
        raise ValueError("Expected the common initial state and an acceptance flag per trial")
    mask = linear.chart.edge_mask
    previous = x0
    travel = x0.new_zeros(len(x0))
    frames = []
    for t, (x, take) in enumerate(zip(candidates, accepted, strict=True)):
        linear.chart.require_feasible(x)
        obs = linear.observe(x, reference=False)
        freq = flow_distribution(obs.equilibrium.state.q)
        if t == 0:
            start, flow0 = obs, freq
        cost, margin, success = task.score(obs, start)
        # A trial may be retained but rejected for the next update.
        travel = travel + take * tv(previous, x)
        previous = torch.where(take[:, None], x, previous)
        sample = dict(cost=cost, ok=margin >= 0, success=success, p=obs.power,
                      net=tv(x, x0), flow_tv=tv(freq, flow0), travel=travel,
                      share_eff=1 / (x.square() / x0.masked_fill(~mask, 1.)).sum(1))
        if obs.potential is not None:
            sample["u"] = obs.potential
        if guard is not None:
            excess = obs.equilibrium.state.p - guard.limit
            sample["excess"] = excess.masked_fill(~guard.mask, -torch.inf).amax(1)
            sample["guard_ok"] = sample["excess"] <= guard.tolerance
        if any(not v.isfinite().all() for v in sample.values()):
            raise ValueError("Nonfinite physical score")
        frames.append(sample)
    data = {k: torch.stack([f[k] for f in frames]).numpy() for k in frames[0]}
    data["accepted"] = accepted.numpy()
    return data


def prefix(data, budgets):
    """Indices into paid trials. Selecting a graph never changes the accepted history."""
    take = data["accepted"]
    last, best, first, losses = select(data["cost"], data["ok"], take)
    if not data["ok"][0].all():
        raise ValueError("The U15 linear tasks require feasible initial designs")
    rejected = np.cumsum(~take, axis=0)
    for budget in budgets:
        if not 1 <= budget <= len(take):
            raise ValueError("Cannot fill a missing budget prefix")
        t = budget - 1
        yield budget, dict(last=last[t], best=best[t], rejected=rejected[t],
                           losses=losses[t], held=(first[t] >= 0) & (losses[t] == 0),
                           travel=data["travel"][t])


def advantage(p_p, u_p, p_u, u_u, p0):
    """Positive on both axes iff the endpoint-specific choices each beat the other."""
    return (p_u - p_p) / p0, (u_p - u_u) / 10.


def equal_first(linear, x, pairs):
    """First proposal only. Scale both endpoints down after material projection."""
    i, j = (torch.as_tensor(idx, dtype=torch.long) for idx in zip(*pairs, strict=True))
    delta = x - linear.initial
    mass = tv(x, linear.initial)
    matched = torch.minimum(mass[i], mass[j])
    z = linear.initial.clone()
    for ix in (i, j):
        z[ix] += delta[ix] * (matched / mass[ix].clamp_min(1.e-30))[:, None]
        torch.testing.assert_close(tv(z[ix], linear.initial[ix]), matched, atol=1.e-11, rtol=0.)
    linear.chart.require_feasible(z)
    # Solve just the two endpoint rows per graph, not unused intermediate weights.
    idx = torch.cat([i, j])
    top = linear.top
    co = linear.chart
    topo = replace(top, **{k: v[idx] for k, v in vars(top).items()})
    chart = replace(co, lengths=co.lengths[idx], edge_mask=co.edge_mask[idx], budget=co.budget[idx])
    service = replace(linear.service, **{k: getattr(linear.service, k)[idx]
                                        for k in ("mask", "limit", "scale")})
    sub = type(linear)(chart, linear.initial[idx], topo, linear.base[idx], linear.loads[idx],
                       service=service, nodal=linear.nodal[idx])
    obs = sub.observe(z[idx], reference=False)
    a, b = obs.power.chunk(2)
    u, v = obs.potential.chunk(2)
    ok, ou = (service.margin(obs.equilibrium.state, True).amin(1) >= 0).chunk(2)
    return a, u, b, v, matched, ok & ou


def tradeoff(rows):
    """Counterfactual values for one graph, seed, guard and delivery rule. Never pool budgets."""
    by_weight = {r["weight"]: r for r in rows}
    if len(rows) != 5 or set(by_weight) != set(WEIGHTS):
        raise ValueError("Need the five distinct weights for the same graph")
    if len({(r["graph"], r["task"], r["method"], r["budget"], r["selection"]) for r in rows}) != 1:
        raise ValueError("Cannot exchange solutions across tasks")
    ordered = [by_weight[w] for w in WEIGHTS]
    p0, u0 = ordered[0]["p0"], ordered[0]["u0"]
    np.testing.assert_allclose([(r["p0"], r["u0"]) for r in ordered],
                               [(p0, u0)] * 5, rtol=1.e-11, atol=1.e-11)
    p = np.array([r["p"] for r in ordered])
    u = np.array([r["u"] for r in ordered])
    valid = np.array([r["ok"] for r in ordered], dtype=bool)
    w = np.array(WEIGHTS)[:, None]
    perf = w * np.log(p / p0) + (1. - w) * (u - u0) / 10.
    np.testing.assert_allclose(perf.diagonal(), [r["cost"] for r in ordered], atol=1.e-10)
    a, b = advantage(p[-1], u[-1], p[0], u[0], p0)
    joint = bool(ordered[0]["success"] and ordered[-1]["success"])
    endpoint_ok = bool(valid[0] and valid[-1])
    if not endpoint_ok:
        label = "infeasible"
    elif a > EPS and b > EPS:
        label = "specialized"
    elif a < -EPS and b < -EPS:
        label = "reversed"
    elif a > EPS and b < -EPS:
        label = "power_dominates"
    elif a < -EPS and b > EPS:
        label = "source_dominates"
    else:
        label = "near_tie"
    monotone = bool((np.diff(p) / p0 <= EPS).all() and (np.diff(u) / 10. >= -EPS).all())
    pair = dict(joint=joint, endpoint_ok=endpoint_ok, category=label,
                own=joint and label == "specialized", all_ok=bool(valid.all()),
                monotone=monotone if valid.all() else None)
    for i, r in enumerate(ordered):
        r["reuse_gap"] = perf[i, i] - perf[i, valid].min() if valid[i] else None
        if 0 < i < 4 and valid[i] and endpoint_ok:
            r["vs_ends"] = perf[i, i] - min(perf[i, 0], perf[i, -1])
    return pair

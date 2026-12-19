#!/usr/bin/env python3
"""Frozen GenFP deep-gap diagnostics. NumPy only; never trains or loads a dataset.

Run ``python genfp_deep_gap_diagnostic.py demo --out toy_results.json``.
Run ``python genfp_deep_gap_diagnostic.py analyze --records frozen_records.json
--out analysis.json`` after the separate native probe has produced records.

The demonstration is a constructed model, NOT measurements of V0.1. All action
comparisons use actual material movement .5*L1 after feasibility, and certify
that matched endpoints are attainable by V0.1's existing box-softmax executor.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import unittest

import numpy as np

COMMIT = "c88151cde5aa1e44c35fdaa1c82d86379169b48f"
SCHEMA = "genfp.deep-gap.records.v1"
TOL = 2e-10
FAMILY_ARMS = {"support": ["support_joint", "support_top1", "support_topk", "support_randomk"],
               "topology": ["adjacent_pair", "matched_null_pair", "pair_best_single"],
               "price": ["full_matched", "current_uniform", "current_deficit", "binding_permuted", "no_request"],
               "amplitude": ["amplitude_half", "amplitude_full", "amplitude_double"]}


def movement(x, y):
    return float(.5 * np.abs(np.asarray(y) - np.asarray(x)).sum())


def feasible(x, lo, hi):
    x, lo, hi = map(lambda z: np.asarray(z, dtype=np.float64), (x, lo, hi))
    if (x.ndim != 1 or x.shape != lo.shape or x.shape != hi.shape or
            not np.isfinite(x).all() or abs(x.sum()-1.) > TOL or
            (x < lo-TOL).any() or (x > hi+TOL).any()):
        raise ValueError("Not a feasible box-simplex material vector")
    return x


def box_softmax(logits, lo, hi):
    """Independent NumPy implementation of the exact same mathematical map."""
    z, lo, hi = map(lambda v: np.asarray(v, dtype=np.float64), (logits, lo, hi))
    if z.ndim != 1 or not np.isfinite(z).all() or (lo <= 0).any():
        raise ValueError("This diagnostic requires strictly positive active material")
    if (lo > hi).any() or lo.sum() > 1.+TOL or hi.sum() < 1.-TOL:
        raise ValueError("Empty material box")
    if abs(lo.sum()-1.) < 1e-14:
        return lo.copy()
    if abs(hi.sum()-1.) < 1e-14:
        return hi.copy()
    z = z-z.max()
    left, right = np.min(z-np.log(hi)), np.max(z-np.log(lo))
    for _ in range(100):
        mid = .5*(left+right)
        mass = np.exp(np.clip(z-mid, np.log(lo), np.log(hi))).sum()
        if mass > 1.:
            left = mid
        else:
            right = mid
    y = np.exp(np.clip(z-.5*(left+right), np.log(lo), np.log(hi)))
    return feasible(y, lo, hi)


def native_use(x, y, lo, hi):
    """Certificate: range(log(y/x))<=8 => y=BoxSoftmax(log(x)-8*use).

    Used as a sufficient certificate; endpoints outside it are not accepted.
    The code does not enlarge V0.1's action permissions.
    """
    x, y = feasible(x, lo, hi), feasible(y, lo, hi)
    if (x <= 0).any() or (y <= 0).any():
        raise ValueError("Positive support is required for the inverse executor")
    r = np.log(y/x)
    if np.ptp(r) > 8.+1e-10:
        raise ValueError("Endpoint not certified attainable in one V0.1 step")
    use = .5-(r-.5*(r.max()+r.min()))/8.
    if (use < -1e-10).any() or (use > 1.+1e-10).any():
        raise ValueError("Inverse release coefficient outside [0,1]")
    use = np.clip(use, 0., 1.)
    replay = box_softmax(np.log(x)-8.*use, lo, hi)
    if not np.allclose(replay, y, atol=TOL, rtol=0.):
        raise ValueError("Executor roundtrip failed")
    return use


def shrink_native(x, y, target, lo, hi):
    """Exactly match actual movement along the feasible endpoint segment."""
    native_use(x, y, lo, hi)
    actual = movement(x, y)
    if target < -1e-14 or target > actual+TOL:
        raise ValueError("Only a contraction of the existing attainable action is allowed")
    if actual <= 1e-14:
        if target > 1e-14:
            raise ValueError("Cannot expand a no-op")
        return np.asarray(x).copy(), np.full_like(x, .5)
    z = np.asarray(x)+(max(0., target)/actual)*(np.asarray(y)-np.asarray(x))
    use = native_use(x, z, lo, hi)
    if abs(movement(x, z)-target) > TOL:
        raise ValueError("Post-execution movement mismatch")
    return z, use


def direction_endpoint(x, direction, amount_cap, lo, hi):
    """Use a prespecified balanced material direction, with no outcome queries.

    Binary search uses only boxes and the analytic inverse-executor certificate.
    It neither solves an equilibrium nor evaluates any service objective.
    """
    x, d = feasible(x, lo, hi), np.asarray(direction, dtype=float)
    if not np.isfinite(d).all() or abs(d.sum()) > 1e-10:
        raise ValueError("Direction must conserve material")
    norm = .5*np.abs(d).sum()
    if norm < 1e-14:
        return x.copy(), 0.
    d = d/norm
    cap = float(amount_cap)
    for j in range(len(x)):
        if d[j] > 0:
            cap = min(cap, float((hi[j]-x[j])/d[j]))
        elif d[j] < 0:
            cap = min(cap, float((lo[j]-x[j])/d[j]))
    if cap < -TOL:
        raise ValueError("Initial vector violates material bounds")
    low, high = 0., max(0., cap)
    for _ in range(64):
        mid = .5*(low+high)
        z = x+mid*d
        if (z <= 0).any() or np.ptp(np.log(z/x)) > 8.:
            high = mid
        else:
            low = mid
    y = x+low*d
    native_use(x, y, lo, hi)
    return y, movement(x, y)


def transfer_direction(receivers, donor_weights, recipient_weights=None):
    donors = np.asarray(donor_weights, dtype=float)
    receivers = np.asarray(receivers, dtype=int)
    if len(receivers) == 0 or donors.sum() <= 0 or (donors[receivers] > 1e-14).any():
        raise ValueError("Recipient and donor sets must be nonempty and disjoint")
    d = -donors/donors.sum()
    a = np.ones(len(receivers)) if recipient_weights is None else np.asarray(recipient_weights)
    if (a < 0).any() or a.sum() <= 0:
        raise ValueError("Invalid recipient allocation")
    d[receivers] = a/a.sum()
    return d


def prespecified_directions(x, y, service_score, edges, seed=0, group_size=3):
    """Action families derived only from the already available 1F+3T packet.

    'support_*' truncates the frozen proposal and is NOT a topology-group model.
    'adjacent_pair' is an explicit preregistered adjacency proxy; its null has
    equal cardinality, identical donors and closest mean current service score.
    The null search reads b, not a physical oracle. Neither arm is selected using
    observed success. Missing/degenerate groups are retained as unavailable.
    """
    x, y, b = map(np.asarray, (x, y, service_score))
    edges = np.asarray(edges, dtype=int)
    delta = y-x
    donor = np.maximum(-delta, 0.)
    positive = np.flatnonzero(delta > 1e-12)
    out = {"support_joint": delta}
    meta = {"recipient_count": int(len(positive)), "topology_proxy": "shared_endpoint"}
    if donor.sum() <= 1e-14 or len(positive) == 0:
        return out, {**meta, "reason": "zero_proposal"}
    rank = positive[np.lexsort((positive, -b[positive]))]
    k = min(group_size, len(rank))
    rng = np.random.default_rng(seed)
    random_ids = rng.choice(positive, k, replace=False)
    out["support_top1"] = transfer_direction(rank[:1], donor)
    out["support_topk"] = transfer_direction(rank[:k], donor, delta[rank[:k]])
    out["support_randomk"] = transfer_direction(random_ids, donor, delta[random_ids])
    meta.update(k=int(k), support_random_degenerate=bool(k == len(rank)))
    pool = np.flatnonzero(donor < 1e-14)
    # For an adjacency proxy we allow useful resources omitted by the learned
    # positive support. Existing donor distribution is held fixed.
    pool = pool[b[pool] > float(np.dot(b, donor/donor.sum()))]
    pairs, nulls = [], []
    for i, j in itertools.combinations(pool.tolist(), 2):
        shared = bool(set(edges[i]).intersection(edges[j]))
        (pairs if shared else nulls).append((i, j))
    if not pairs or not nulls:
        meta["topology_unavailable"] = "no_adjacent_pair_or_no_disjoint_null"
        return out, meta
    pair = min(pairs, key=lambda ij: (-float(b[list(ij)].mean()), ij))
    target = float(b[list(pair)].mean())
    null = min(nulls, key=lambda ij: (abs(float(b[list(ij)].mean())-target), ij))
    single = min(pair, key=lambda i: (-float(b[i]), i))
    out["adjacent_pair"] = transfer_direction(pair, donor)
    out["matched_null_pair"] = transfer_direction(null, donor)
    out["pair_best_single"] = transfer_direction([single], donor)
    meta.update(pair=list(pair), null_pair=list(null),
                linear_score_mismatch=float(b[list(null)].mean()-target))
    return out, meta


def match_directions(x, directions, cap, lo, hi):
    proposals = {name: direction_endpoint(x, d, cap, lo, hi)[0]
                 for name, d in directions.items()}
    common = min(movement(x, y) for y in proposals.values())
    rows = {name: shrink_native(x, y, common, lo, hi)[0]
            for name, y in proposals.items()}
    return rows, common


def _series_flow(x):
    a, b = x[:2]**2
    return float(10.*a*b/(a+b))


def demo():
    x = np.array([.1, .1, .8])
    lo, hi = np.full(3, .001), np.ones(3)
    threshold = .3
    group = np.array([.25, .25, .5])
    single = np.array([.4, .1, .5])
    q0, qg, qs = map(_series_flow, (x, group, single))
    # With pressure drop 10 and x1=x2=.1, dQ/dx1=dQ/dx2=.5. Both directions
    # have identical first-order predictions but different finite outcomes.
    grad = np.array([.5, .5, 0.])
    pred = q0+float(grad@(group-x))
    assert abs(pred-(q0+grad@(single-x))) < 1e-15
    assert q0 < .2*threshold and qg >= threshold and qs < threshold
    assert abs(movement(x, group)-.3) < 1e-14
    assert abs(movement(x, single)-.3) < 1e-14
    use_group = native_use(x, group, lo, hi)
    native_use(x, single, lo, hi)
    half_a, half_b = x+np.array([.15, 0., -.15]), x+np.array([0., .15, -.15])
    mixed_interaction = qg-_series_flow(half_a)-_series_flow(half_b)+q0
    assert mixed_interaction > 0.
    # Linear synchronized compensation; interactions vanish exactly, but both
    # resources are required to satisfy all rows with this total movement.
    m0 = np.array([-.2, -.2])
    K = np.array([[1., 0., 0.], [0., 1., 0.]])
    both = np.array([.2, .2, -.4])
    one = np.array([.4, 0., -.4])
    assert (m0+K@both >= -1e-14).all()
    assert (m0+K@one < 0).any()
    # Counterexample 1: a single beneficial coordinate is sufficient; failure
    # at a shorter finite budget is amplitude, not missing group membership.
    xc = np.array([.1, .9])
    deficit = lambda z: max(0., .25-z[0]**2)
    small = np.array([.3, .7])
    large = np.array([.5, .5])
    assert deficit(small) > 0 and deficit(large) == 0
    native_use(xc, small, [.001]*2, [1.]*2)
    native_use(xc, large, [.001]*2, [1.]*2)
    # Counterexample 2: depth alone cannot certify recoverability: the best
    # attainable Q under x1+x2<=.999 is below an excessive threshold.
    q_upper = 10.*(.999/2.)**2/2.
    assert q_upper < 2.
    # Counterexample 3: a parallel service sum rewards concentration; grouping
    # is worse at equal movement in a different legitimate physical network.
    q_parallel = lambda z: float(10.*(z[0]**2+z[1]**2))
    assert q_parallel(single) > q_parallel(group)
    # 15 finite updates: frozen constant release contrast need not reach a
    # threshold, even though a larger contrast with exactly the same one-
    # recipient mechanism does. This is not a new trained policy.
    def trace(constant):
        z, history = xc.copy(), [float(xc[0])]
        for _ in range(15):
            z = box_softmax(np.log(z)-8*np.array(constant), [.001]*2, [1.]*2)
            history.append(float(z[0]))
        return history
    weak, strong = trace([.495, .505]), trace([.49, .51])
    assert max(weak) < .5 and max(strong) >= .5
    return {"schema": "genfp.deep-gap.toy.v1", "commit_context": COMMIT,
            "status": "constructed_examples_only_not_V0.1_measurements",
            "series_group_example": {"initial": x.tolist(), "threshold": threshold,
                "initial_relative_deficit": 1-q0/threshold,
                "group": group.tolist(), "singleton": single.tolist(),
                "actual_movement_each": .3, "initial_flow": q0,
                "group_flow": qg, "singleton_flow": qs,
                "identical_first_order_prediction": pred,
                "mixed_interaction_full_group_vs_two_half_legs": mixed_interaction,
                "group_executor_use": use_group.tolist(),
                "group_recovered": True, "singleton_recovered": False},
            "linear_compensation": {"group_margins": (m0+K@both).tolist(),
                "singleton_margins": (m0+K@one).tolist(), "mixed_interaction": 0.},
            "amplitude_counterexample": {"service_law": "Q=x1^2", "service_threshold": .25,
                "weak_release_gap": .01, "strong_release_gap": .02,
                "weak_16_states": weak, "strong_16_states": strong,
                "weak_service_16_states": [v*v for v in weak],
                "strong_service_16_states": [v*v for v in strong],
                "weak_final_service": weak[-1]**2, "strong_final_service": strong[-1]**2,
                "same_single_recipient": True},
            "infeasible_counterexample": {"service_upper_bound": q_upper, "target": 2.},
            "parallel_counterexample": {"group_flow": q_parallel(group),
                "singleton_flow": q_parallel(single), "same_movement": .3}}


def cluster_interval(differences, clusters, seed=20261219, draws=3000):
    """Event-weighted paired effect; resample whole graph clusters, incl. seeds."""
    d = np.asarray(differences, dtype=float)
    groups = defaultdict(list)
    for value, graph in zip(d, clusters, strict=True):
        groups[str(graph)].append(float(value))
    if not groups:
        return {"mean": None, "ci95": None, "graph_balanced_mean": None,
                "graph_balanced_ci95": None, "graph_clusters": 0,
                "event_seed_or_cut_pairs": 0}
    sums = np.array([sum(v) for v in groups.values()])
    counts = np.array([len(v) for v in groups.values()])
    rng = np.random.default_rng(seed)
    means = sums/counts
    ids = rng.integers(len(sums), size=(draws, len(sums)))
    estimates = sums[ids].sum(1)/counts[ids].sum(1)
    balanced_estimates = means[ids].mean(1)
    return {"mean": float(d.mean()), "ci95": np.quantile(estimates, [.025, .975]).tolist(),
            "estimand": "event_seed_or_cut_weighted_paired_effect",
            "graph_balanced_mean": float(means.mean()),
            "graph_balanced_ci95": np.quantile(balanced_estimates, [.025, .975]).tolist(),
            "graph_clusters": len(groups), "event_seed_or_cut_pairs": len(d),
            "resampling_unit": "base_graph_with_all_events_seeds_and_cuts"}


def trajectory_metrics(row):
    cost, ok = np.asarray(row["cost"], dtype=float), np.asarray(row["feasible"], dtype=bool)
    if len(cost) != 16 or len(ok) != 16 or not np.isfinite(cost).all():
        raise ValueError("Each frozen trajectory must contain 16 finite scored states")
    success = np.asarray(row.get("success", ok), dtype=bool)
    if len(success) != 16:
        raise ValueError("Invalid success trajectory")
    hits = np.flatnonzero(success)
    valid = np.flatnonzero(ok)
    return {"recovered": bool(len(hits)), "first_success": int(hits[0]) if len(hits) else None,
            "last_feasible": bool(ok[-1]), "best_feasible_cost": float(cost[valid].min()) if len(valid) else None,
            "best_feasible_step": int(valid[np.argmin(cost[valid])]) if len(valid) else None,
            "relapsed_after_success": bool(len(hits) and not ok[hits[0]:].all()),
            "initial_gap": float(row["gap_normalized"][0]),
            "last_gap": float(row["gap_normalized"][-1]),
            "cumulative_movement": float(sum(row.get("movement", [])))}


def analyze(document):
    if document.get("schema") != SCHEMA or document.get("commit") != COMMIT:
        raise ValueError("Unknown record schema or non-frozen source commit")
    if document.get("split") != "synthetic_development":
        raise ValueError("Only explicitly authorized synthetic development records are accepted")
    traces = document.get("trajectories", [])
    keyed, aggregate = {}, defaultdict(list)
    for row in traces:
        key = (str(row["case_id"]), int(row["seed"]), row["arm"])
        if key in keyed:
            raise ValueError("Duplicate trajectory identity")
        value = trajectory_metrics(row)
        keyed[key] = (row, value)
        aggregate[(row["arm"], int(row["seed"]))].append((row, value))
    summaries = []
    for (arm, seed), values in sorted(aggregate.items()):
        cohorts = [("all", lambda row: True),
                             ("normalized_gap_gt_0.8", lambda row: row["gap_normalized"][0] > .8),
                             ("native_relative_gap_gt_0.8", lambda row: row["gap_relative_native"][0] > .8)]
        if document.get("published_deep_cohort_verified"):
            cohorts.append(("published_deep_event_ids", lambda row: bool(row["published_deep"])))
        for cohort, flag in cohorts:
            sample = [v for r, v in values if flag(r)]
            times = [v["first_success"] for v in sample if v["recovered"]]
            summaries.append({"arm": arm, "seed": seed, "cohort": cohort, "denominator": len(sample),
                "recovered": sum(v["recovered"] for v in sample),
                "last_feasible": sum(v["last_feasible"] for v in sample),
                "relapsed": sum(v["relapsed_after_success"] for v in sample),
                "median_first_success_on_own_success_set": float(np.median(times)) if times else None})
    paired = []
    arms = sorted(set(r["arm"] for r in traces)-{"full"})
    baseline_keys = {(case, seed) for case, seed, arm in keyed if arm == "full"}
    for arm in arms:
        arm_keys = {(case, seed) for case, seed, aa in keyed if aa == arm}
        if arm_keys != baseline_keys:
            raise ValueError(f"Unpaired trajectory denominator for {arm}; do not discard failures")
        delta, clusters, win, loss = [], [], 0, 0
        for case, seed in sorted(baseline_keys):
            r0, a0 = keyed[(case, seed, "full")]
            rr, aa = keyed[(case, seed, arm)]
            d = int(aa["recovered"])-int(a0["recovered"])
            delta.append(d); clusters.append(r0["graph_id"])
            win += d > 0; loss += d < 0
        paired.append({"arm": arm, "versus": "full", "wins": win, "losses": loss,
                       **cluster_interval(delta, clusters)})
    cuts = document.get("counterfactuals", [])
    cut_by = defaultdict(dict)
    for row in cuts:
        key = (str(row["case_id"]), int(row["seed"]), int(row["step"]), row["family"])
        if row["arm"] in cut_by[key]:
            raise ValueError("Duplicate counterfactual arm at one frozen cut")
        cut_by[key][row["arm"]] = row
    if cuts or document.get("counterfactual_design"):
        design = document.get("counterfactual_design")
        if not design:
            raise ValueError("Counterfactual records require the preregistered cut/family design")
        families = design["families"]
        if not families or any(f not in FAMILY_ARMS for f in families):
            raise ValueError("Unknown counterfactual family")
        expected = {(case, seed, t, f) for case, seed in baseline_keys
                    for t in design["cut_steps"] for f in families}
        if set(cut_by) != expected:
            raise ValueError("Missing or extra frozen cuts; keep unavailable cuts as explicit records")
        for key, table in cut_by.items():
            if set(table) != set(FAMILY_ARMS[key[3]]):
                raise ValueError(f"Missing/extra preregistered arms at {key}; no silent denominator change")
    controls = {"support_top1": "support_joint", "support_topk": "support_joint",
                "support_randomk": "support_joint", "pair_best_single": "adjacent_pair",
                "matched_null_pair": "adjacent_pair", "current_uniform": "full_matched",
                "current_deficit": "full_matched", "binding_permuted": "full_matched",
                "no_request": "full_matched", "amplitude_half": "amplitude_full",
                "amplitude_double": "amplitude_full"}
    effects, metadata_rows = defaultdict(list), defaultdict(list)
    unavailable, totals = defaultdict(int), defaultdict(int)
    reasons = defaultdict(lambda: defaultdict(int))
    for cut_key, table in cut_by.items():
        initial, _ = keyed[(cut_key[0], cut_key[1], "full")]
        cohort_flags = {"all": True,
            "normalized_gap_gt_0.8": initial["gap_normalized"][0] > .8,
            "native_relative_gap_gt_0.8": initial["gap_relative_native"][0] > .8}
        if document.get("published_deep_cohort_verified"):
            cohort_flags["published_deep_event_ids"] = bool(initial["published_deep"])
        for arm, base in controls.items():
            if arm not in FAMILY_ARMS[cut_key[3]]:
                continue
            a, b = table[arm], table[base]
            if a["family"] != "amplitude" and abs(a["movement"]-b["movement"]) > 2e-9:
                raise ValueError("Claimed equal-movement cut is not actually matched")
            for cohort, belongs in cohort_flags.items():
                for at in ("aggregate", str(cut_key[2])):
                    for seed_scope in ("pooled", str(cut_key[1])):
                        bucket = (arm, base, cohort, at, seed_scope)
                        totals[bucket] += 0  # Keep even empty deep cohorts explicit.
                        if not belongs:
                            continue
                        totals[bucket] += 1
                        metadata_rows[bucket].append(a.get("design_metadata", {}))
                        if not a.get("identifiable", True) or not b.get("identifiable", True):
                            unavailable[bucket] += 1
                            reason = a.get("design_metadata", {}).get("reason", "zero_or_unavailable_action")
                            reasons[bucket][reason] += 1
                            continue
                        effects[bucket].append((float(a["gap_after"]-b["gap_after"]),
                            a["graph_id"], int(a["feasible_after"])-int(b["feasible_after"])))
    cut_effects = []
    for key in sorted(totals):
        rows = effects[key]
        meta = metadata_rows[key]
        amplitude = [m[key[0]] for m in meta if key[0] in m and "achieved_factor" in m[key[0]]]
        mismatch = [float(m["linear_score_mismatch"]) for m in meta if "linear_score_mismatch" in m]
        cut_effects.append({"arm": key[0], "versus": key[1], "initial_cohort": key[2],
            "step_scope": key[3], "seed_scope": key[4],
            "metric": "candidate_minus_control_worst_normalized_gap_negative_is_better",
            "total_preregistered_pairs": totals[key], "identifiable_pairs": len(rows),
            "missing_pairs": 0, "not_identifiable_count": unavailable[key],
            "unavailable_reasons": dict(reasons[key]),
            "effect_population": "conditional_on_identifiable_actions; unavailable_counts_are_not_dropped",
            "one_step_success_net": sum(v[2] for v in rows),
            "linear_score_mismatch_range": [min(mismatch), max(mismatch)] if mismatch else None,
            "amplitude_requested_amount_certified_fraction": float(np.mean([m["certified_requested_amount"] for m in amplitude])) if amplitude else None,
            "amplitude_achieved_factor_range": [min(m["achieved_factor"] for m in amplitude), max(m["achieved_factor"] for m in amplitude)] if amplitude else None,
            **cluster_interval([v[0] for v in rows], [v[1] for v in rows])})
    return {"schema": "genfp.deep-gap.analysis.v1", "commit": COMMIT,
            "trajectory_summary": summaries, "paired_recovery": paired,
            "frozen_cut_effects": cut_effects, "budget_ledger": document.get("budget_ledger"),
            "interpretation": ["Frozen cuts establish local action effects, not closed-loop coverage gains.",
                "The two deep-gap definitions are separate; reproducing the published 84 requires archived event IDs/definition.",
                "Graph-cluster intervals keep repeated events, seeds and cuts together.",
                "Amplitude contrasts intentionally vary movement and are not group-coordination evidence."]}


class DiagnosticTests(unittest.TestCase):
    def test_examples(self):
        self.assertTrue(demo()["series_group_example"]["group_recovered"])

    def test_shrink_and_native_roundtrip(self):
        rng = np.random.default_rng(1827)
        for _ in range(30):
            x = rng.dirichlet(np.ones(7)*2.)
            lo, hi = x*.1, np.minimum(1., x*3.)
            y = box_softmax(np.log(x)-8.*rng.random(7), lo, hi)
            for fraction in (0., .1, .7, 1.):
                z, use = shrink_native(x, y, fraction*movement(x, y), lo, hi)
                np.testing.assert_allclose(box_softmax(np.log(x)-8.*use, lo, hi), z, atol=TOL)
                self.assertAlmostEqual(movement(x, z), fraction*movement(x, y), places=10)

    def test_unattainable_rejected(self):
        with self.assertRaises(ValueError):
            native_use(np.array([1e-7, 1.-1e-7]), np.array([.9, .1]), [1e-8]*2, [1.]*2)

    def test_group_candidates(self):
        x = np.full(6, 1/6)
        y = x+np.array([.04, .03, .02, .01, -.05, -.05])
        edges = np.array([[0, 1], [1, 2], [3, 4], [4, 5], [0, 5], [1, 5]])
        d, meta = prespecified_directions(x, y, [3., 2., 2.5, 1.5, -1., -2.], edges)
        self.assertIn("adjacent_pair", d)
        self.assertIn("matched_null_pair", d)
        matched, common = match_directions(x, d, .1, np.full(6, .001), np.ones(6))
        self.assertGreater(common, 0.)
        for z in matched.values():
            self.assertAlmostEqual(movement(x, z), common, places=10)

    def test_cluster_keeps_dependence(self):
        r = cluster_interval([1., 1., -1., -1.], ["A", "A", "B", "B"], draws=100)
        self.assertEqual(r["graph_clusters"], 2)
        self.assertEqual(r["mean"], 0.)

    def test_reject_real_records(self):
        with self.assertRaises(ValueError):
            analyze({"schema": SCHEMA, "commit": COMMIT, "split": "real_holdout"})

    def test_success_and_last_state_are_distinct(self):
        rows = []
        for seed in (0, 1):
            for case in (0, 1):
                for arm in ("full", "candidate"):
                    ok = [False]*16
                    if case == 0:
                        ok[2] = True  # Both recover once, then relapse.
                    elif arm == "candidate":
                        ok[10:] = [True]*6
                    rows.append({"case_id": str(case), "graph_id": str(case), "seed": seed,
                        "arm": arm, "cost": [1.]*16, "feasible": ok, "success": ok,
                        "gap_normalized": [.9]+[0. if v else .4 for v in ok[1:]],
                        "gap_relative_native": [.9]*16})
        doc = {"schema": SCHEMA, "commit": COMMIT, "split": "synthetic_development",
               "trajectories": rows}
        out = analyze(doc)
        base = next(v for v in out["trajectory_summary"] if v["arm"] == "full" and
                    v["seed"] == 0 and v["cohort"] == "all")
        self.assertEqual((base["denominator"], base["recovered"], base["last_feasible"]), (2, 1, 0))
        self.assertEqual(out["paired_recovery"][0]["wins"], 2)
        self.assertEqual(out["paired_recovery"][0]["graph_clusters"], 2)
        broken = dict(doc, trajectories=rows[:-1])
        with self.assertRaises(ValueError):
            analyze(broken)

    def test_native_manifest_rejects_holdout_before_io(self):
        from genfp_frozen_probe import preflight
        import tempfile
        from unittest.mock import patch
        with self.assertRaises(ValueError):
            preflight({"schema": "genfp.deep-gap.manifest.v1", "commit": COMMIT,
                       "split": "real_holdout"})
        # A mislabeled synthetic manifest must not even hash the protected path.
        # This file is a dummy created for this test, never an actual dataset.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"real_holdout"/"public"/"tasks.pt"
            p.parent.mkdir(parents=True)
            p.write_bytes(b"dummy access-control fixture")
            with patch("genfp_frozen_probe.digest", side_effect=AssertionError("read before rejection")):
                with self.assertRaises(ValueError):
                    preflight({"schema": "genfp.deep-gap.manifest.v1", "commit": COMMIT,
                               "split": "synthetic_development", "data": {
                                   "path": str(p), "sha256": "0"*64,
                                   "origin": "public_synthetic_development"}})

    def test_cut_strata_use_initial_depth_and_refuse_missing_arms(self):
        trace = {"case_id": "A", "graph_id": "G", "seed": 0, "arm": "full", "cost": [1.]*16,
                 "feasible": [False]*16, "gap_normalized": [.9]+[.1]*15,
                 "gap_relative_native": [.9]+[.1]*15}
        cuts = [{"case_id": "A", "graph_id": "G", "seed": 0, "step": 3,
                 "family": "support", "arm": arm, "identifiable": True, "movement": .1,
                 "gap_before": .1, "gap_after": .2 if arm != "support_joint" else .3,
                 "feasible_after": False} for arm in FAMILY_ARMS["support"]]
        doc = {"schema": SCHEMA, "commit": COMMIT, "split": "synthetic_development",
               "trajectories": [trace], "counterfactuals": cuts,
               "counterfactual_design": {"cut_steps": [3], "families": ["support"]}}
        result = analyze(doc)
        deep = [r for r in result["frozen_cut_effects"] if r["initial_cohort"] == "normalized_gap_gt_0.8"]
        self.assertTrue(deep)
        self.assertTrue(all(r["total_preregistered_pairs"] == 1 for r in deep))
        with self.assertRaises(ValueError):
            analyze(dict(doc, counterfactuals=cuts[:-1]))
        with self.assertRaises(ValueError):
            analyze(dict(doc, counterfactuals=[]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["demo", "selftest", "analyze"], nargs="?", default="demo")
    p.add_argument("--records", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.mode == "selftest":
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(DiagnosticTests)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(0 if result.wasSuccessful() else 1)
    if a.mode == "demo":
        report = demo()
    else:
        if a.records is None:
            p.error("analyze requires --records")
        report = analyze(json.loads(a.records.read_text()))
    text = json.dumps(report, indent=2, allow_nan=False)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text+"\n")
        print(a.out)
    else:
        print(text)


if __name__ == "__main__":
    main()

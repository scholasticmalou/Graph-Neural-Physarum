"""Independent, analytic checks of the linear design scorecard."""
import math
import unittest

import networkx as nx
import numpy as np
import torch

from experiments.baselines.linear_metrics import (WEIGHTS, bm_reference, flow_distribution,
                                                  power_lower_bound, prefix, replay, tradeoff, tv)
from experiments.baselines.report_linear import paired_interval, transitions
from experiments.transport_adapters import Linear
from src.genfp import Task
from src.genfp_response import Objects
from src.material_coordinates import MaterialCoordinates
from src.physical_observables import PreparedTopology


def star():
    # One free source with injection 3, three fixed potentials 0,2,4 and one padding slot.
    em = torch.tensor([[True, True, True, False]])
    length = torch.ones((1, 4), dtype=torch.double)
    co = MaterialCoordinates(length, length[:, 0]*3, em, 1., .25, 2.)
    top = PreparedTopology(torch.tensor([[[0, 0, 0, 0], [1, 2, 3, 0]]]), em,
                           torch.ones_like(em), torch.tensor([[False, True, True, True]]),
                           torch.zeros_like(em))
    return Linear(co, co.to_shares(length), top, length.new_tensor([[0., 0., 2., 4.]]),
                  length.new_tensor([[3., 0., 0., 0.]]))


def row(w, p, u, ok=True):
    return dict(graph="G", method="X", task="guard", weight=w, budget=16, selection="best",
                p0=10., u0=10., p=p, u=u, ok=ok, success=ok,
                cost=w * math.log(p / 10.) + (1.-w)*(u-10.)/10.)


class LinearMetrics(unittest.TestCase):
    def test_bm_hexagon(self):
        # Radius 1 triangular lattice with one corner source, 6 unit sinks.
        g = nx.wheel_graph(7)
        h = nx.bfs_tree(g, 1)
        f = [1+len(nx.descendants(h, j)) for _, j in h.edges]
        self.assertEqual(sum(f), 9)
        budget = 12.
        k = [budget*q/sum(f) for q in f]
        power = sum(q*q/c for q, c in zip(f, k))
        self.assertAlmostEqual(bm_reference(g, 1, {i:1. for i in g if i != 1}, budget), power)
        with self.assertRaises(ValueError):
            bm_reference(g, 1, {12:1.}, budget)

    def test_mixed_lower_bound(self):
        net = star()
        lb = power_lower_bound(net).item()
        self.assertAlmostEqual(lb, .25*8 + 9/6)
        for a in (-.7, -.2, 0., .4, .75):
            x = net.initial.new_tensor([[1+a, 1-a, 1., 0.]]) / 3
            net.chart.require_feasible(x)
            obs = net.observe(x, reference=False)
            self.assertAlmostEqual(obs.power.item(), 11 + 4*a - 4*a*a/3)
            self.assertGreaterEqual(obs.power.item(), lb)

    def test_acceptance_and_protection(self):
        net = star()
        series = net.initial.new_tensor([[1,1,1,0],[.5,1.5,1,0],[.8,1.2,1,0]])[:,None,:] / 3
        take = torch.tensor([[True],[False],[True]])
        guard = Objects(False, ~net.top.fixed, net.base.new_full((1,4), 3.2),
                        torch.ones_like(net.base), -1., 1.e-6)
        out = replay(net, Task(), series, take, guard)
        self.assertEqual(out["guard_ok"][:,0].tolist(), [True, False, True])
        self.assertTrue(out["ok"].all())
        self.assertFalse(out["success"][0,0])
        self.assertAlmostEqual(out["share_eff"][0,0], 1.)
        last = dict(prefix(out, (2,3)))[3]
        self.assertEqual((last["best"][0], last["last"][0]), (1, 2))
        self.assertAlmostEqual(last["travel"][0], .2/3)
        with self.assertRaises(ValueError):
            list(prefix(out, (4,)))
        net.service = guard
        guarded = replay(net, Task(), series, take)
        last = dict(prefix(guarded, (3,)))[3]
        self.assertEqual(last["best"][0], 2)
        self.assertTrue(last["held"][0])
        take[1] = True
        lost = dict(prefix(replay(net, Task(), series, take), (3,)))[3]
        self.assertEqual(lost["losses"][0], 1)
        with self.assertRaises(ValueError):
            replay(net, Task(), series.flip(0), take)

    def test_flow_orientation_not_scale(self):
        q = torch.tensor([[3., -1., 0.]])
        v = torch.tensor([[2., 2., 0.]])
        distance = lambda a,b: tv(flow_distribution(a),flow_distribution(b)).item()
        self.assertEqual(distance(q, 3*q), 0.)
        self.assertEqual(distance(q, -q), 1.)
        self.assertEqual(distance(v, q), distance(-v, -q))
        with self.assertRaises(ValueError):
            flow_distribution(q*0)

    def test_cross_cost_not_same_as_joint(self):
        same = [row(w, 9., 9.) for w in WEIGHTS]
        info = tradeoff(same)
        self.assertTrue(info["joint"] and info["monotone"])
        self.assertFalse(info["own"])
        paired = [row(w, 9.-w, 8.+w) for w in WEIGHTS]
        self.assertTrue(tradeoff(paired)["own"])
        paired[0] = row(0., 7., 7., False)
        self.assertEqual(tradeoff(paired)["category"], "infeasible")
        self.assertIsNone(paired[0]["reuse_gap"])
        self.assertAlmostEqual(paired[-1]["reuse_gap"], 0.)
        with self.assertRaises(ValueError):
            tradeoff(same[:-1])
        same[0]["graph"] = "other"
        with self.assertRaises(ValueError):
            tradeoff(same)

    def test_clusters_and_no_common_design(self):
        groups = [dict(graph=g, nodes="24") for g in "aabb"]
        self.assertEqual(paired_interval(groups, [1.]*4, [False]*4, True), [None]*3)
        point, lo, hi = paired_interval(groups, [1.,-1.,2.,-2.], [True]*4, False)
        self.assertEqual((point, lo, hi), (0.,0.,0.))

    def test_specialization_can_fall_while_both_improve(self):
        key = dict(selection="best", graph="g", method="a", task="plain")
        pairs = [dict(key, budget="2", own="True", category="specialized"),
                 dict(key, budget="16", own="False", category="power_dominates")]
        stops = [dict(key, budget=k, weight=w, cost=j) for k,j in
                 (("2", "-0.1"), ("16", "-0.3")) for w in ("1.0", "0.0")]
        r, = transitions(stops, pairs)
        self.assertTrue(r["both_better"])
        self.assertAlmostEqual(r["source_K"], -2.)
        self.assertAlmostEqual(r["power_pct"], 100*math.expm1(-.2))


if __name__ == "__main__":
    unittest.main()

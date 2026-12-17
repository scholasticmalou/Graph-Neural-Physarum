"""Regression tests for the single-network conduction/radiation adapter."""
import unittest
from dataclasses import replace

import torch

from experiments.extensions.thermal.thermal_physics import ThermalNetwork, ThermalSystem


PAIR = ThermalNetwork(edges=((0, 2), (1, 2)), lengths=(1., 1.), heat=(10., 10., 0.),
                      fixed=(0., 0., 300.), area=(0., .06, 0.), ambient=320.,
                      limit=(323., 323., float("inf")), minimum=.1, maximum=.9)


class ThermalTest(unittest.TestCase):
    def test_bad_inputs_fail_before_iteration(self):
        for args in (dict(heat=(-1., 10., 0.)), dict(heat=(1., 2., 3.)),
                     dict(lengths=(0., 1.)), dict(area=(-.01, .06, 0.)), dict(ambient=0.),
                     dict(fixed=(0., 0., -300.)), dict(edges=((0, 3), (1, 2))),
                     dict(area=(0., float("nan"), 0.)), dict(limit=(0., 1., 1.))):
            with self.subTest(args=args), self.assertRaises(ValueError):
                ThermalSystem(replace(PAIR, **args))
        with self.assertRaisesRegex(ValueError, "unanchored"):
            ThermalSystem(PAIR, disabled=(0,))
        with self.assertRaisesRegex(ValueError, "unanchored"):
            ThermalSystem(replace(PAIR, heat=(0., 0., 0.)), disabled=(0,))
        with self.assertRaises(ValueError):
            ThermalSystem(PAIR, disabled=(2,))

    def test_budget_is_conduction_only(self):
        system = ThermalSystem(PAIR)
        for shares in ((.1, .1), (-.1, 1.1), (.95, .05), (.4, .4, .2)):
            with self.subTest(shares=shares), self.assertRaises(ValueError):
                system.solve(torch.tensor(shares, dtype=torch.float64))

    def test_twins(self):
        start = torch.tensor([.5, .5], dtype=torch.float64)
        step = torch.tensor([.1, -.1], dtype=torch.float64)
        first = ThermalSystem(PAIR)
        second = ThermalSystem(replace(PAIR, area=(.06, 0., 0.)))
        a, b = first.solve(start), second.solve(start)
        for k in ("temperature", "conduction", "radiation"):
            self.assertTrue(torch.equal(getattr(a, k), getattr(b, k)))
        for graph, sign in ((first, 1.), (second, -1.)):
            right, wrong = graph.solve(start + sign*step), graph.solve(start - sign*step)
            self.assertTrue(right.ok)
            self.assertFalse(wrong.ok)
            self.assertLess(right.mean_rise, a.mean_rise)
            self.assertGreater(wrong.mean_rise, a.mean_rise)
            self.assertLess(wrong.radiation.min(), 0.)

    def test_broken_edge_and_zero_load(self):
        x = torch.tensor([.5, .5], dtype=torch.float64)
        broken = ThermalSystem(PAIR, disabled=(1,))
        r = broken.solve(x)
        self.assertAlmostEqual(float(r.conduction[1]), 0.)
        self.assertAlmostEqual(float(r.radiation[1]), 10.)
        self.assertFalse(r.ok)
        empty = ThermalSystem(replace(PAIR, heat=(0., 0., 0.))).solve(x)
        self.assertIsNone(empty.mean_rise)
        self.assertLess(empty.radiation[1], 0.)
        self.assertLess(float(empty.residual.abs().max()), 1e-9)

    def test_endpoint_gradient(self):
        sys = ThermalSystem(PAIR)
        x = torch.tensor([.1, .9], dtype=torch.float64, requires_grad=True)
        v = x.new_tensor([1., -1.])
        r = sys.solve(x)
        grad, = torch.autograd.grad(r.mean_rise, x)
        fd = (sys.solve((x+1e-7*v).detach()).mean_rise-r.mean_rise.detach())/1e-7
        torch.testing.assert_close(grad @ v, fd, rtol=2e-5, atol=2e-5)


if __name__ == "__main__":
    unittest.main()

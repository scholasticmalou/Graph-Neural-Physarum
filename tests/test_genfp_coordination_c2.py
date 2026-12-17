"""Structural and numerical invariants for the five frozen C2 action sets."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from experiments.coordination.action_space import (
    LEVELS, Scene, line_max, proposals, ray_interval,
)
from experiments.coordination.decision_audit import GAMMA, rate_response
from experiments.coordination.run_c2 import check_ladder


class ActionSpaceTests(unittest.TestCase):
    def setUp(self):
        self.scene = Scene(np.array([[2*GAMMA, 1.], [1., 3.]]), 1)
        self.p = np.array([.5, 0.])

    def test_ray_can_enter_and_leave(self):
        assert_allclose(ray_interval(np.array([-.1, .3]), np.array([.5, -.5]), 1.), [.2, .6])
        self.assertIsNone(ray_interval(np.array([-.5]), np.zeros(1), 1.))
        self.assertIsNone(ray_interval(np.array([-.1]), np.array([.5]), .1))

    def test_projection(self):
        s = Scene(np.array([[1.5*GAMMA, 1.], [1., 3.]]), 1)
        p, e = s.projection()
        assert_allclose(p, [1., .5], atol=1e-10)
        self.assertLess(e, 1e-8)
        assert_allclose(self.scene.projection()[0], np.ones(2))

    def test_all_off(self):
        s = Scene(np.array([[1.5*GAMMA, 1.], [1., 3.]]), 1)
        x = np.ones(2)
        a = [s.recover(x, -x, name)[0] for name in LEVELS]
        check_ladder(a, "A")
        self.assertFalse(a[0]["reachable"])
        assert_allclose([r["move"] for r in a[1:]], .5)

    def test_needs_activation(self):
        s, p, d = self.scene, self.p, np.array([0., .4])
        a = [s.improve(p, d, name)[0] for name in LEVELS]
        a[-1].update(s.necessity(p, d))
        check_ladder(a, "B")
        for row in a[:-1]:
            self.assertAlmostEqual(row["gain"], 0.)
        self.assertGreater(a[-1]["gain"], .5)
        self.assertAlmostEqual(a[-1]["no_new_up"], 0.)
        self.assertAlmostEqual(a[0]["alpha"], 0.)

    def test_larger_amplitude_and_flip(self):
        s, p = self.scene, self.p
        a = [s.improve(p, np.array([.01, .3]), name)[0] for name in LEVELS]
        self.assertGreater(a[2]["linear"], a[1]["linear"])
        a = [s.improve(p, np.array([-.01, .3]), name)[0] for name in LEVELS]
        self.assertGreater(a[3]["linear"], a[2]["linear"])
        self.assertAlmostEqual(a[3]["linear"], a[4]["linear"])

    def test_line_bound(self):
        rng = np.random.default_rng(72)
        for _ in range(5):
            h = np.exp(rng.normal(1, 2, (4, 4)))
            x = rng.random(4)
            d = rng.random(4)-x
            t, best, _ = line_max(h, x, d)
            assert_allclose(rate_response(h, x+t*d)[0].sum(), best)
            grid = np.linspace(0, 1, 10001)[:, None]
            p = x+grid*d
            total = 1+p@h.T
            rates = np.log2(total / (total-p*h.diagonal())).sum(1)
            self.assertGreaterEqual(best+1.1e-6, rates.max())

    def test_proposals_permute(self):
        h = np.array([[5., 1., 3.], [2., 6., .3], [4., .2, 4.]])
        x, order = np.array([1., .5, .2]), [1, 0, 2]
        def get(mat, p):
            s = Scene(mat, 2)
            return proposals(p, s.state(p, check=False)[1], s.k, s.margin(p))
        a, b = get(h, x), get(h[order][:, order], x[order])
        for name in a:
            assert_allclose(a[name][order], b[name], atol=1e-13)
            self.assertTrue(np.all((x+a[name] >= 0) & (x+a[name] <= 1)))


if __name__ == "__main__":
    unittest.main()

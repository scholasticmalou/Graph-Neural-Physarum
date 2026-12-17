"""Independent arithmetic, invariance and response checks for the C1 design audit."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from experiments.coordination.decision_audit import (
    GAMMA, SEED, binding, direct_lp, eliminate, feedback, matrices,
    pair_audit, paired_gains, qos, rate_response,
)


class CoordinationTests(unittest.TestCase):
    def test_dense_binding(self):
        rows = binding()
        self.assertEqual(len(rows), 6)
        for a in matrices(.2):
            self.assertTrue((a > 0).all())
            x = np.array([.25, .25, .5])
            assert_allclose(a @ x, .8 * .375 + .2 * .45)
            order = [2, 0, 1]
            d = np.array([.1, .1, -.2])
            assert_allclose(feedback(a[::-1, order], x[order], d[order], .1),
                            feedback(a, x, d, .1)[order])

    def test_intersection_boundary(self):
        for a in matrices(0):
            assert_allclose(a @ [.25, .25, .5], .375)
            assert_allclose(a @ [0, 0, 1], [.5, 0])

    def test_pull_is_smooth_worst_margin_gradient(self):
        x = np.array([.25, .25, .5])
        delta = np.array([.1, .1, -.2])
        v = np.array([1., -1., 0.])
        for k in matrices(.2):
            def score(y):
                return -.1 * np.logaddexp.reduce((.45-k @ y)/.1)

            diff = (score(x+delta+1e-5*v) - score(x+delta-1e-5*v)) / 2e-5
            assert_allclose(diff, v @ feedback(k, x, delta, .1), atol=1e-9)

    def test_controlled_surplus_is_not_discarded(self):
        h = np.array([[10., .4, .8], [.1, 7., .2], [.3, .5, 2.]])
        u, f, g = qos(h, 2)
        _, a, transfer = eliminate(u, f, g)
        v = np.array([.4])
        s = np.array([.15, .10])
        extra = np.linalg.solve(np.eye(2)-f, s)
        p = a + transfer @ v + extra
        assert_allclose(p - f@p - g@v - u, s)
        self.assertTrue((p <= 1).all())
        self.assertTrue((rate_response(h, np.r_[p, v])[0][:2] > 1.5).all())
        # Two noninterfering links: minimum supporting p_C does not maximize sum-rate.
        diag = np.diag([4., 4.])
        low = rate_response(diag, np.array([GAMMA/4, 1.]))[0]
        high = rate_response(diag, np.ones(2))[0]
        self.assertGreater(high.sum(), low.sum())

    def test_feasibility_boundaries(self):
        for h, ok in ((np.diag([GAMMA, GAMMA]), True),
                      (np.diag([GAMMA, .1]), False),
                      (np.array([[10., 10.], [10., 10.]]), False)):
            _, a, _ = eliminate(*qos(h, 2))
            self.assertEqual(a is not None and a.max() <= 1., ok)
            self.assertEqual(direct_lp(h, 2) is not None, ok)

    def test_reallocation_activates_an_idle_coordinate(self):
        h = np.array([[2*GAMMA, 1.], [1., 3.]])
        p = np.array([.5, 0.])
        d = np.array([0., .4])
        better = np.array([2/15, 4/15])
        before = rate_response(h, p)[0]
        assert_allclose(before, [1.5, 0.])
        assert_allclose(np.linalg.norm(better, 1), np.linalg.norm(d, 1))
        for step in (.001, .5, 1.):
            self.assertLess(rate_response(h, p+step*d)[0][0], 1.5)
        assert_allclose(rate_response(h, p+better)[0], [1.5, np.log2(1+24/49)])
        safe = rate_response(h, p+np.array([.2, .2]))[0]
        self.assertTrue((safe > before).all())

    def test_pair_control(self):
        triples = np.array([[0, 1, 2]])
        for z, expected in (([[.5, 2, 1.5], [.5, .1, 1.5]], 1),
                            ([[.5, 1, 1.5], [.5, 1, 1.5]], 0),
                            ([[.2, .2, .2], [.2, .2, .2]], 0)):
            stats, v = pair_audit(np.array(z), triples)
            self.assertEqual(stats["robust"], expected)
            if expected:
                assert_allclose(v.sum(1), v[0].sum())
                loads = v @ np.array(z).T
                assert_allclose(loads.sum(1), loads[0].sum())
                self.assertGreater(loads[0].max(), 1.05)
                self.assertLess(loads[1].max(), .95)

    def test_native_response(self):
        h = np.array([[4., .1, .2], [.3, 2., .1], [2., .1, 3.]])
        p = np.array([.3, .5, .7])
        v = np.array([-.1, .2, .4])
        w = np.array([.4, .2, -.1])
        order = [2, 0, 1]
        r, j = rate_response(h, p)
        rp, jp = rate_response(h[order][:, order], p[order])
        assert_allclose(rp, r[order])
        assert_allclose(jp, j[order][:, order])
        u, f, g = qos(h, 2)
        mat = np.column_stack([np.eye(2)-f, -g])
        def raw_slack(x):
            return x[:2] - GAMMA*np.array([(1+.1*x[1]+.2*x[2])/4,
                                           (1+.3*x[0]+.1*x[2])/2])
        assert_allclose(mat @ p - u, raw_slack(p))
        for jac, function in ((j, lambda x: rate_response(h, x)[0]), (mat, raw_slack)):
            diff = (function(p+1e-5*v)-function(p-1e-5*v)) / 2e-5
            assert_allclose(jac @ v, diff, atol=1e-9)
            assert_allclose((jac.T @ w[:len(diff)]) @ v, w[:len(diff)] @ diff, atol=1e-9)

    def test_paired_gains(self):
        (_, a), (_, b) = paired_gains(np.random.default_rng(SEED))
        assert_allclose(a.diagonal(), b.diagonal())
        self.assertFalse(np.allclose(a, b))


if __name__ == "__main__":
    unittest.main()

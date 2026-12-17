"""Checks for the index-free feedback identity and C3-M offline intervention."""
import unittest

import numpy as np
import torch

from experiments.coordination.audit_marginal import audit, variants
from experiments.coordination.constraint_requests import Opportunity, evidence, match_moves
from experiments.coordination.decision_audit import paired_gains
from experiments.coordination.policy_c3 import Coordinator
from experiments.coordination.refresh_policy import Refresh
from experiments.coordination.report_marginal import decompose, oracle, rank_mass


class TestMarginal(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.effect = torch.tensor([[[-1., -2., 0.], [1., -1., -1.], [2., 4., 0.],
                                     [-3., 0., 0.]]], dtype=torch.float64)
        self.units = self.effect.new_tensor([[2., 1., 3.]])
        self.w = self.effect.new_tensor([[1., 2., 4.]])

    def test_normalization_and_shared_limits(self):
        route = Opportunity.from_actions(self.effect, self.units)
        torch.testing.assert_close(route.send(self.w), self.w.new_tensor([[1., 3.5, 0., 1/3]]))
        for i in range(4):
            self.assertAlmostEqual(route.send((-self.effect[:, i]).relu())[0, i].item(),
                                   float(i != 2))

    def test_independent_renumbering_and_units(self):
        p, q = [2, 0, 1], [2, 0, 3, 1]
        old = Opportunity.from_actions(self.effect, self.units).send(self.w)
        route = Opportunity.from_actions(self.effect[:, q][:, :, p], self.units[:, p])
        torch.testing.assert_close(route.send(self.w[:, p]), old[:, q])
        a = self.effect.new_tensor([[.1, 10., 2., .01]])
        b = self.effect.new_tensor([[2., 5., 1.]])
        new = Opportunity.from_actions(self.effect*a[:, :, None]/b[:, None], self.units*b)
        torch.testing.assert_close(new.send(self.w/b)*a, old)

    def test_features_joint_permutation(self):
        args = [self.w, self.units, self.w, self.units, -self.w]
        ref = evidence(*args)
        shuffled = evidence(*(v.flip(1) for v in args))
        for name in ref:
            torch.testing.assert_close(ref[name], shuffled[name])
        args[3] = args[3].flip(1)
        mismatch = evidence(*args)
        self.assertFalse(torch.equal(ref["I_trend"], mismatch["I_trend"]))

    def test_cross_interventions(self):
        m = torch.arange(12).view(6, 2)
        a = torch.tensor([[1., 2., 3.], [0., 0., 0.]])
        b = a.new_ones(a.size())
        x, y = match_moves(a, b)
        torch.testing.assert_close(x, a/2)
        torch.testing.assert_close(y[1], a[1])
        movement, hidden = variants(a, (a, m), (b, -m))
        state = hidden.view(2, 8, 3, 2)
        for k in range(8):
            torch.testing.assert_close(state[:, k].reshape(6, 2), -m if k%4>=2 else m)
            torch.testing.assert_close(movement[:, k], (a, b, a, b, x, y, x, y)[k])

    def test_interaction_account(self):
        # The full action contributes 4, the write 2, and their interaction 6.
        pair = np.array([0., 4., 2., 12., 0., 1., 2., 3.]).reshape(1, 8, 1)
        effect = decompose(pair)
        self.assertEqual(effect["direction"].item(), 1.)
        self.assertEqual(effect["size"].item(), 6.)
        self.assertEqual(effect["write"].item(), 5.)
        self.assertEqual(effect["net"].item(), 12.)

    def test_no_hidden_redistribution(self):
        # The mean permits shifting a shortfall from the second to the first object.
        deficit = np.array([[[.1, .4], [.3, .1], [.2, .2]]])
        table = np.stack([np.zeros((1, 3)), deficit.mean(-1), [[6., 5., 2.]]], axis=-1)
        result = oracle(table, deficit)
        self.assertEqual(result["delivery"][1].item(), 4.)
        self.assertEqual(result["mean_gap"][1].item(), 3.)
        self.assertEqual(result["each"][1].item(), 0.)

    def test_weighted_tie(self):
        denom, hits = rank_mass(np.array([0, 1, 0, 0]), np.array([2., 0., 1., 4.]),
                                np.array([.1, .2, .2, .4]))
        self.assertEqual((denom, hits), (7., 2.5))

    def test_archived_policy_and_counterfactuals(self):
        rng = np.random.default_rng(191)
        h = torch.tensor(np.stack([dict(paired_gains(rng))[2000] for _ in range(4)]))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(733)
            net = Coordinator().double()
            with torch.no_grad():
                net.read[-1].weight.normal_(0., .04)
        x = torch.ones_like(h[:, 0])
        outputs, _ = audit(h, x, net)
        scene = Refresh(h)
        rates = scene.observe(outputs["power"][:, -1])[1]
        torch.testing.assert_close(outputs["outcome"][:, -1, 3, 2], rates.mean(1))
        self.assertTrue(torch.isfinite(outputs["evidence"]).all())
        self.assertTrue((outputs["power"] >= -1.e-12).all())


if __name__ == "__main__":
    unittest.main()

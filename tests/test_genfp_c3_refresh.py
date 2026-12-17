"""Feasible descent and eligibility refresh: regression tests beyond neural scores."""
import unittest

import torch

from experiments.coordination.refresh_policy import Refresh
from experiments.coordination.policy_c3 import limit, mv
from experiments.coordination.decision_audit import GAMMA


class RefreshTest(unittest.TestCase):
    def test_population_bound(self):
        rng = torch.Generator().manual_seed(23)
        def sample(*shape):
            return torch.rand(*shape, generator=rng, dtype=torch.float64)
        h = sample(48, 8, 8)
        h.diagonal(dim1=1, dim2=2).mul_(18).add_(1)
        s = Refresh(h, 5)
        x = torch.ones(48, 8, dtype=torch.float64)
        lower = x.clone()
        for _ in range(15):
            old = s.observe(x)
            d = -limit(s.capacity(x, old, "slack")*sample(*x.shape))
            x = x+d
            after = s.observe(x)
            torch.testing.assert_close(after[2],old[2]+mv(s.k,d))
            assert (after[2] >= old[2].clamp_max(0.)-1e-12).all()
            lower -= s.capacity(lower,s.observe(lower),"slack")
            assert (lower <= x+1e-12).all()
            mask = s.observe(lower)[2] < -1e-10
            assert (after[2][mask] < 0).all()

    def test_new_slack_can_activate_an_untouched_coordinate(self):
        h = torch.tensor([[[2*GAMMA,1.],[1.,2.]]],dtype=torch.float64)
        scene = Refresh(h, 1)
        x = torch.ones((1,2),dtype=torch.float64)
        before = scene.capacity(x, scene.observe(x), "slack")
        torch.testing.assert_close(before, torch.tensor([[0.,1.]],dtype=x.dtype))
        x -= before*.5
        after = scene.capacity(x, scene.observe(x), "slack")
        torch.testing.assert_close(after, torch.tensor([[.25,.5]],dtype=x.dtype))

    def test_zero_and_no_crosstalk(self):
        h = torch.eye(4,dtype=torch.float64)[None]*4
        scene = Refresh(h, 2)
        x = torch.tensor([[1.,0.,.5,0.]],dtype=torch.float64)
        cap = scene.capacity(x,scene.observe(x),"slack")
        torch.testing.assert_close(cap,torch.tensor([[1-GAMMA/4,0,.5,0]],dtype=x.dtype))
        self.assertTrue(torch.isfinite(scene.observe(x-cap)[1]).all())

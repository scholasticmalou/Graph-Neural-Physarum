import unittest

import numpy as np
import torch

from experiments.coordination.equal_future import align, pack, report
from experiments.coordination.fork_wireless import trial
from experiments.coordination.policy_c3 import Coordinator
from experiments.coordination.delayed import run
from experiments.coordination.decision_audit import paired_gains


class TestFork(unittest.TestCase):
    def test_alignment_with_different_centres(self):
        x = torch.tensor([[[.4,.6],[.1,.9]],[[.2,.8],[.7,.3]]],dtype=torch.double)
        y = torch.tensor([[[.3,.7],[.1,.9]],[[.8,.2],[.6,.4]]],dtype=torch.double)
        alt,s = align(x,y)
        torch.testing.assert_close((alt-x).abs().sum(-1),x.new_tensor([[.2,0.],[.2,0.]]))
        torch.testing.assert_close(alt.sum(-1),torch.ones_like(x[:,:,0]))
        self.assertTrue((s<=1).all())
        self.assertTrue((s>=0).all())

    def test_strict_flip_and_failure_are_distinct(self):
        x = np.array([[[[0.],[.1],[.3]]],[[[0.],[-.1],[.1]]]])
        cost = np.array([[[3.,1.,4.]],[[3.,2.,2.]]])
        gap = np.zeros((2,1,3,2))
        def get():
            return next(report(pack(x,cost,gap,1.e-6,np.array([1.e-8]))))
        r = get()
        self.assertEqual((r["early"],r["cost_flip"],r["reverse"],r["lost"]),(0,1,1,0))
        gap[0,0,-1,0] = .1
        r = get()
        self.assertEqual((r["cost_flip"],r["lost"],r["reverse"]),(0,1,1))
        gap[0,0,1,0] = .5
        self.assertEqual(get()["early"],-1)
        x[1,0,-1,0] = .8
        with self.assertRaises(AssertionError):
            get()

    @torch.no_grad()
    def test_closed_loop_preserves_first_and_replays_factual(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(20261217)
        h = np.array([dict(paired_gains(rng))[2000] for _ in range(3)])
        p = np.ones((len(h),100))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            net = Coordinator().double()
            net.read[-1].weight.normal_(0.,.03)
        ref = run(torch.from_numpy(h),torch.from_numpy(p),"relay",net,trace=True)[1].numpy()
        z = trial(h,p,net,ref,5)
        self.assertTrue((z["dom"][1,:,1]).all())
        np.testing.assert_array_equal(z["ok"][:,:,-1],z["locks"]==16)
        np.testing.assert_allclose(z["first"][0],ref[:,5])

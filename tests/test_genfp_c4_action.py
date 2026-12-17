"""C4-A: prefix, cost, information timing and action binding."""
import unittest

import numpy as np
import torch

from experiments.coordination.action_views import views
from experiments.coordination.action_value import accounts, better, greedy, savings, readouts
from experiments.coordination.action_radio import tangent, Refresh
from experiments.coordination.audit_action_value import relative_gap, conflict


class ActionValueTest(unittest.TestCase):
    def test_same_proposal_identity_across_drivers(self):
        v = np.array([[[10.,12.],[11.,10.]], [[10.,11.],[10.,13.]],
                      [[-5.,-4.],[-3.,-5.]]])
        flips, floor = conflict(relative_gap(v))
        np.testing.assert_equal(flips,[True,False,True])
        np.testing.assert_allclose(floor,[5.,0.,10.])

    def test_two_checks_share_both_records_and_lose_final_step(self):
        p = np.full((2,16),9.)
        p[:,2] = 4.
        ok = np.ones_like(p,bool)
        ok[1] = False
        track = np.zeros((2,2,11,3))
        track[:,:,:,0] = 8.
        track[:,:,:,1] = 1.
        track[1,1,0,0] = 3.
        track[0,:,-1,0] = 1.
        inc,v,w = accounts(p,ok,track,5)
        np.testing.assert_equal(inc,[4.,np.inf])
        np.testing.assert_equal(v,[[1.,1.],[4.,3.]])
        np.testing.assert_equal(w,[[4.,3.],[4.,3.]])
        np.testing.assert_equal(greedy(track),[False,True])

    def test_paid_oracle_matches_one_less_check(self):
        rng = np.random.default_rng(126)
        p = rng.random((12,16))
        ok = rng.random(p.shape)>.9
        for t in (1,5):
            path = rng.random((2,12,16-t,3))
            path[...,1] = path[...,1]>.95
            prior,one,two = accounts(p,ok,path,t)
            short = path[:,:,:-1]
            expected = np.where(short[...,1]>0,short[...,0],np.inf).min((0,2))
            np.testing.assert_equal(two.min(0),np.minimum(prior,expected))
            self.assertTrue((one.min(0)<=two.min(0)).all())

    def test_failures_and_signed_rate(self):
        inf = np.inf
        a,b = np.array([4.,inf,inf,-5.,3.]),np.array([inf,3.,inf,-4.,3.])
        np.testing.assert_equal(better(a,b),[True,False,False,True,False])
        np.testing.assert_equal(savings(a,b),[np.nan,np.nan,np.nan,25.,0.])

    def test_no_unpaid_access_to_holdout_outcomes(self):
        rng = np.random.default_rng(30)
        p = rng.random((16,16))+2
        track = rng.random((2,16,11,3))
        track[...,1] = 1.
        ok = np.ones_like(p,bool)
        blocks = [rng.random((16,3)) for _ in range(4)]
        def extract():
            prior, single, paid = accounts(p,ok,track,5)
            return readouts(p,ok,track,prior,5,blocks,np.repeat([0,1],8),True,single,paid)
        before = extract()
        p[8:,5:] = 500
        track[1,8:,:,0] += 1000
        after = extract()
        for view in "OAHR":
            np.testing.assert_equal(before[view][8:],after[view][8:])

    def test_zero_motion_empty_service_and_permutation(self):
        x = torch.tensor([[.25,.5,.25],[1.,0.,0.]],dtype=torch.double)
        h = torch.arange(12,dtype=x.dtype).reshape(2,3,2)
        y = x.repeat(2,1,1)
        y[0,0] += x.new_tensor([.1,-.1,0.])
        y[1,0] += x.new_tensor([0.,-.1,.1])
        def run(p):
            return views(x[:,p],y[:,:,p],h[:,p],x,x>1.,y,y.sum(2))
        a,b = run([0,1,2]),run([2,1,0])
        for k in a:
            torch.testing.assert_close(a[k],b[k])
            self.assertTrue(a[k].isfinite().all())
        self.assertGreater(a["H"][0].abs().sum(),0.)

    def test_wireless_first_order_sign(self):
        h = torch.rand((2,64,64),generator=torch.Generator().manual_seed(44),dtype=torch.double)
        scene = Refresh(h)
        x = torch.full_like(scene.direct,.5)
        d = torch.stack([x,-x])
        _,_,slope = tangent(scene,x,x+d)
        rate = lambda y: scene.observe(y)[1].mean(1)
        fd = (rate(x+1e-5*x)-rate(x-1e-5*x))/2e-5
        torch.testing.assert_close(slope[0],-fd/rate(x),atol=1e-9,rtol=1e-7)
        torch.testing.assert_close(slope[0],-slope[1])

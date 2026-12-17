import unittest

import numpy as np
import torch

from experiments.coordination.decision_audit import GAMMA, qos
from experiments.coordination.direction_gate import check, lp_direction, match, rates, rollout
from experiments.coordination.equal_step import compare, match as equal
from experiments.coordination.measured_large import depth, group
from experiments.coordination.measured_stress import gains, feasible
from experiments.coordination.policy_c3 import Coordinator
from experiments.coordination.reach_certificate import witness
from experiments.coordination.verify_stress import obstruction, physical


class TestFinish(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_matching_missing_signals(self):
        s = np.array([[-30,100,100],[-20,-45,100],[100,-70,-15],[100,100,100]])
        i,j = group(s,3)
        self.assertEqual(s[i,j].sum(),-90)
        missing = s.copy()
        missing[:,2] = 100
        self.assertIsNone(group(missing,3))
        block = s[np.ix_(i,j)][None]
        h = gains(block,j[None],1)
        self.assertTrue((h[block==100]==0).all())
        split = gains(block,j[None],2)
        self.assertTrue((np.diag(h[0])==np.diag(split[0])).all())
        self.assertTrue((split<=h).all())

    def test_actual_budget(self):
        cap = np.array([1.,2.,3.,0.])
        a = match(cap, np.array([[.1,.5,.2,.3],[.1,.9,.2,1.]]),5.)
        self.assertTrue((a<=cap).all())
        np.testing.assert_allclose(a.sum(1),5.)
        s = np.array([[.5,.25,.25]])
        paired = equal(s,np.array([[[.1,.35,.55]],[[.5,.15,.35]]]))
        np.testing.assert_allclose(paired.sum(2),1.)
        np.testing.assert_allclose(abs(paired-s[None]).sum(-1),.2)
        result = compare(np.array([[1.,2.,3.],[0.,1.,3.]]),
                         np.array([[[.1],[0.],[0.]],[[0.],[.2],[0.]]]),1e-8)
        self.assertEqual(list(result),["conflict","dominates","tie"])

    def test_feasibility_and_two_round_certificate(self):
        h = np.array([[5*GAMMA,5,0.,0.],[0.,2*GAMMA,1.,0.],
                      [0.,0.,4.,0.],[0.,0.,0.,3.]])
        u,f,g = qos(h,2)
        self.assertTrue(feasible(h[None],2)[0])
        self.assertEqual(depth(h[None],2)[0],2)
        y = witness(np.ones(4),u,np.c_[f,g],2,1.)
        self.assertTrue((rates(h,y)[-1,:2]>=1.5-1e-8).all())
        self.assertLessEqual(abs(np.diff(y,axis=0)).sum(1).max(),1.+1.e-8)
        h[1,0]=3.
        self.assertTrue(obstruction(h[None])[1][0])
        self.assertFalse(feasible(h[None],2)[0])

    def test_lp_uses_per_object_gap(self):
        h = np.diag([10.,10.,1.,8.])
        x = np.ones(4)
        y = x-.2
        need = np.minimum(1.5,rates(h,y[None])[0,:2])
        d,_ = lp_direction(h,y,x-.5,x,need)
        ok, gain, err = check(h,x,y,np.ones(4)*.5,(y+d*.25)[None],2)
        self.assertTrue(ok[0] and gain[0]>0 and err[0]<1e-10)

    @torch.no_grad()
    def test_variable_size_renumbering(self):
        rng = np.random.default_rng(1841)
        net = Coordinator().double()
        net.read[-1].weight.fill_(.02)
        for n in (4,8,100):
            h = rng.uniform(size=(4,n,n))+np.eye(n)*4
            x = torch.ones(4,n,dtype=torch.double)
            p = rollout(torch.from_numpy(h),x,n//2,net,"on")[0]
            np.testing.assert_allclose(rates(h,p),physical(h,p),atol=1.e-11)
            ids = np.r_[rng.permutation(n//2),rng.permutation(n//2)+n//2]
            shuffled = rollout(torch.from_numpy(h[:,ids][:,:,ids]),x,n//2,net,"on")[0]
            np.testing.assert_allclose(shuffled,p[:,:,ids],atol=1e-9)


if __name__=="__main__":
    unittest.main()

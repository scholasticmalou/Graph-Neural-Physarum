"""Small analytic and accounting regressions for the external adapters."""
import unittest

import numpy as np
import torch

from experiments.baselines.external_learning import CDU,dual_target,penalty_update,primal_loss,optimizers,cdu_step
from experiments.baselines.external_native import Wireless,minimum_qos_power
from experiments.baselines.eval_external import cuts
from experiments.baselines.external_admission import member
from experiments.baselines.elastic_sqp import project_roundoff,derivative_check
from experiments.baselines.external_graph import DesignGraph
from tests.test_genfp_linear_metrics import star
from src.genfp import Task
from src.genfp_response import Objects


class ExternalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def radio(self):
        return Wireless(torch.tensor([[[5.,.1],[.4,4.]]],dtype=torch.double),
                        torch.tensor([[True,False]]))

    def test_minimum_power(self):
        g = self.radio()
        p = minimum_qos_power(g.h,g.constraint)
        self.assertAlmostEqual(p[0,0].item(),(2**1.5-1)/5.)
        self.assertEqual(p[0,1].item(),0.)
        self.assertAlmostEqual(float(g.measure(p).service[0,0]),1.5)

    def test_dual_mask_and_count(self):
        g = self.radio()
        m = CDU().double()
        seq = m(g,g.random_multiplier())
        self.assertEqual((g.bills,len(seq)),(7,7))
        for x,lam,result in seq:
            self.assertEqual(lam[0,1].item(),0.)
            self.assertEqual(result.violation[0,1].item(),0.)
            self.assertTrue(((x>0)&(x<1)).all())

    def test_cdu_alternates(self):
        torch.manual_seed(0)
        g = self.radio()
        net = CDU().double()
        opt = optimizers(net)
        for side in (True,False):
            frozen = net.dual if side else net.primal
            before = [p.detach().clone() for p in frozen.parameters()]
            self.assertGreater(cdu_step(net,g,opt,side)["grad"],0)
            self.assertTrue(all(torch.equal(q,p) for q,p in zip(before,frozen.parameters())))
        self.assertEqual(g.bills,40)

    def test_pdl_equality_inequality(self):
        old = torch.tensor([[1.,0.]])
        res = torch.tensor([[-2.,1.]])
        eq,_ = dual_target(old,res,2.,True)
        pos,v = dual_target(old,res,2.,False)
        self.assertEqual(eq.tolist(),[[-3.,2.]])
        self.assertEqual(pos.tolist(),[[0.,2.]])
        self.assertEqual(v,1.)
        self.assertEqual(float(primal_loss(0.,res,old,2.,False)),-1.)
        self.assertEqual(penalty_update(2.,.7,1.),4.)
        self.assertEqual(penalty_update(2.,.5,1.),2.)

    def test_trials_stay_paid(self):
        trial = dict(cost=np.array([8.,7.,4.,5.,6.]),ok=np.array([False,False,True,True,True]),
                     gap=np.array([2.,1.,0.,0.,0.]),accepted=np.array([True,True,False,True,True]),
                     win=np.array([False,False,True,True,True]))
        q = cuts(trial,"water","FSNet0",False)
        self.assertFalse(q["2"]["best"]["ok"])
        self.assertEqual(q["4"]["best"]["at"],2)
        self.assertEqual(q["4"]["last"]["at"],3)
        self.assertEqual(q["full"]["attempts"],5)
        self.assertEqual(q["16"]["rejected"],1)

    def test_sqp_cap(self):
        x = np.array([.3,.4,.3])
        new,err = project_roundoff(x,x*.5,x*2.,np.array([.2,.4,.400000001]),.1)
        self.assertAlmostEqual(new.sum(),1.)
        self.assertLess(err,1.e-7)
        self.assertLessEqual(abs(new-x).sum(),.2000000001)

    def test_node_jacobian(self):
        ds = star()
        ds.service = Objects(False,ds.top.free,ds.base+1.,torch.ones_like(ds.base))
        self.assertLess(derivative_check(ds,Task()),1.e-7)
        g = DesignGraph(ds,Task())
        self.assertEqual(int(g.constraint.sum()),1)
        self.assertFalse(g.static[~g.valid].any())

    def test_clone_public_member(self):
        raw = {"x":torch.ones(2,5),"const":4.}
        one = member(raw,0,2)
        one["x"].fill_(0.)
        self.assertTrue(raw["x"].all())
        self.assertEqual(one["const"],4.)


if __name__=="__main__":
    unittest.main()

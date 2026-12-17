"""Candidate ledgers and the effect of normalizing before removing the common score."""
import math
import unittest
import numpy as np
import torch

from experiments.unification.budget_delivery import select, validate_selector
from src.box_softmax import box_softmax
from src.material_coordinates import MaterialCoordinates


class BudgetDelivery(unittest.TestCase):
    def test_rejections_failure_and_prefix(self):
        validate_selector()

    def test_cheapest_qualified_per_prefix(self):
        rng = np.random.default_rng(11)
        j = rng.integers(-4, 5, size=(16, 24))
        ok = rng.random(j.shape) < .4
        take = rng.random(j.shape) < .8
        take[0] = True
        last, best, first, lost = select(j,ok,take)
        for k in range(j.shape[1]):
            active = []
            for t in range(len(j)):
                active.append(t if take[t,k] else active[-1])
                accepted = [a for a,v in enumerate(active) if ok[v,k]]
                valid = [a for a in range(t+1) if ok[a,k]]
                self.assertEqual(last[t,k],active[-1])
                self.assertEqual(best[t,k],min(valid,key=lambda a:j[a,k],default=-1))
                self.assertEqual(first[t,k],min(accepted,default=-1))
                self.assertEqual(lost[t,k],sum(ok[a,k] and not ok[b,k] for a,b in zip(active,active[1:])))

    def test_shift_and_tv(self):
        x = torch.full((2,2),.5,dtype=torch.float64)
        g = x.new_tensor([[1.,-1.],[100.,98.]])
        co = MaterialCoordinates(torch.ones_like(x),x.new_full((2,),2.),x.bool(),1.,.1,2.)
        raw = box_softmax(x.log()-.25*g,co)
        torch.testing.assert_close(raw[0],raw[1])
        norm = box_softmax(x.log()-.25*g/g.abs().amax(1,True),co)
        tv = .5*(norm-x).abs().sum(1)
        torch.testing.assert_close(tv,x.new_tensor([.5*math.tanh(.25),.5*math.tanh(.0025)]))
        centered = g-(g.amax(1,True)+g.amin(1,True))/2
        z = box_softmax(x.log()-.25*centered/centered.abs().amax(1,True),co)
        torch.testing.assert_close(z[0],z[1])

    def test_span_bound_with_boxes(self):
        gen = torch.Generator().manual_seed(110)
        x = torch.rand((64,17),generator=gen,dtype=torch.float64)+.1
        x = x/x.sum(1,True)
        co = MaterialCoordinates(x,torch.ones(64,dtype=x.dtype),x.bool(),1.,.9,1.2)
        a = 2*torch.randn(x.shape,dtype=x.dtype,generator=gen)
        y = box_softmax(x.log()+a,co)
        co.require_feasible(y)
        self.assertTrue(((y==co.lower)|(y==co.upper)).any())
        self.assertTrue((.5*(y-x).abs().sum(1)<=torch.tanh((a.amax(1)-a.amin(1))/4)+1.e-12).all())


if __name__=="__main__":
    unittest.main()

"""U18 contract checks on tiny generated inputs, separate from the scored panels."""
from copy import deepcopy
from dataclasses import replace
import unittest

import numpy as np
import torch

from experiments.baselines.matrix_fit import PublicGraph, init, multiplier, new, pdl_step
from experiments.baselines.matrix_eval import predict
from experiments.baselines.matrix_precision import FastDecimal, resolve
from experiments.baselines.matrix_scales import audit
from experiments.baselines.native_lattice import equilibrate, lattice
from experiments.baselines.transport_cone import TransportCone


class MatrixChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def batch(self):
        ds,t = new.linear([new.paired(18162000)],guard=True,weights=[1.])
        ds.service = replace(ds.service,limit=ds.service.limit-.4)
        return ds,t

    def test_starting_predictors_equal(self):
        for seed in (0,1):
            a,_,_ = init("fs",seed)
            b,d,_ = init("pdl",seed)
            self.assertEqual(sum(p.numel() for p in b.parameters()),8097)
            for p,q in zip(a.parameters(),b.parameters(),strict=True):
                self.assertTrue(torch.equal(p,q))
            self.assertTrue((d.out.weight==0).all())

    def test_negative_raw_multiplier_is_trainable(self):
        ds,t = self.batch()
        g = PublicGraph(ds,t)
        p,d,opt = init("pdl",1)
        with torch.no_grad():
            d.out.bias.fill_(-.01)
        old = deepcopy(d).requires_grad_(False)
        params = [q.clone().detach() for q in p.parameters()]
        r = pdl_step(p,d,opt,g,1.,old)
        self.assertGreater(r["grad"],0.)
        self.assertGreater(r["target_max"],0.)
        self.assertGreater(d.out.bias.item(),-.01)
        self.assertEqual(old.out.bias.item(),-.01)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(params,p.parameters())))
        self.assertTrue((multiplier(d,g)>=0.).all())
        self.assertFalse(multiplier(d,g)[~g.constraint].any())

    def test_pdl_and_cdu_actual_lengths(self):
        ds,t = self.batch()
        for name,n in (("pdl",2),("cdu",8)):
            net,_,_ = init(name,0)
            x,take,bill = predict(net.eval().requires_grad_(False),name,ds,t,0,"fixture")
            self.assertEqual((len(x),bill["loaded"],bill["gradient"]),(n,n,0))
            self.assertTrue(take.all())
            self.assertTrue(torch.equal(x[0],ds.initial))
            for a in x:
                ds.chart.require_feasible(a)

    def test_scale_equivalence(self):
        ds,t = self.batch()
        row, = audit(ds,t,"function")
        self.assertEqual(row["n"],1)
        self.assertEqual(row["signed"],row["averaged"])
        self.assertEqual(row["error"],0.)

    def test_large_logits_legacy_rounding(self):
        rng = np.random.default_rng(18162026)
        fast = FastDecimal(100)
        for m in (6,15):
            lower = [.05/m]*m
            upper = [2.73/m]*m
            for s in (0.,1.,81000.,-81000.,1.e10):
                z = rng.normal(size=m)
                z[0] = s
                out = fast(z.tolist(),lower,upper)
                self.assertAlmostEqual(sum(out),1.,places=13)
        self.assertEqual(fast.matched,10)
        self.assertIsNone(resolve([2.,1.],[.5,.5],[.9,.9]))

    def test_cone_separates_unpaid_slack_and_material(self):
        _,inc,b,_ = lattice(1)
        e = len(inc)
        cone = TransportCone(torch.from_numpy(inc),2.)
        k = np.full(e,.75)
        value,q,_ = equilibrate(inc,b,k)
        x = torch.from_numpy(b)[None]
        y = cone.encode(*(torch.from_numpy(t)[None] for t in (q,k,q*q/k)))
        self.assertAlmostEqual(float(cone.objective(y)[0]),value)
        out, = cone.verify(x,y)
        self.assertTrue(out["certified"])
        self.assertAlmostEqual(out["physical"],.75*value)
        y[:,0] += .1
        failed, = cone.verify(x,y)
        self.assertFalse(failed["certified"])
        self.assertEqual(failed["solves"],0)
        with self.assertRaises(ValueError):
            TransportCone(torch.from_numpy(inc),.5)


if __name__=="__main__":
    unittest.main()

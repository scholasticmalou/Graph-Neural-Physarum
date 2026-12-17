"""Checks for U17 physical equivalence, diagnostic decomposition and budget boundaries."""
import unittest

import numpy as np
import torch

from experiments.baselines.native_lattice import lattice, equilibrate, bm_update, policy_input
from experiments.baselines.eval_external import cuts
from experiments.baselines.report_transfer import heat_cohorts


class TransferExternalTest(unittest.TestCase):
    def test_native_energy_and_material(self):
        edges, A, b, _ = lattice(2)
        raw = np.random.default_rng(122).lognormal(size=len(edges))
        for gamma in (.5, 1., 2.):
            k = raw / (raw**gamma).mean()**(1/gamma)
            adapter = policy_input(edges, b, k[None], gamma)
            np.testing.assert_allclose(adapter.chart.to_native(adapter.initial)[0], k)
            energy, q, _ = equilibrate(A, b, k)
            with torch.no_grad():
                self.assertAlmostEqual(energy, adapter.observe(adapter.initial, reference=False).power.item())
            new = bm_update(q, gamma)
            self.assertAlmostEqual((new**gamma).sum(), len(k))
            middle = abs(q).dot(np.divide(abs(q), new, out=np.zeros_like(q), where=new>0))
            expected = (abs(q)**(2*gamma/(1+gamma))).sum()**(1+1/gamma)/len(k)**(1/gamma)
            self.assertAlmostEqual(middle, expected)
            self.assertLessEqual(middle, energy+1.e-12)
            self.assertLessEqual(equilibrate(A, b, new)[0], middle+1.e-12)

    def test_shortest_path_optimum(self):
        _, A, b, optimum = lattice(2)
        k = np.ones(len(A))
        for _ in range(15):
            k = bm_update(equilibrate(A, b, k)[1], 1.)
        cost, q, _ = equilibrate(A, b, k)
        self.assertAlmostEqual(cost, optimum, places=8)
        self.assertAlmostEqual(abs(q).sum()**2/len(A), optimum, places=8)

    def test_budget_crossing(self):
        t = np.arange(33)
        trial = dict(cost=40.-t, ok=t>=16, win=t>=16, gap=(16.-t).clip(min=0),
                     count=(t<16).astype(int), accepted=t%2==0)
        score = cuts(trial,"heat","FSNet",True)
        self.assertFalse(score["16"]["best"]["ok"])
        self.assertEqual(score["full"]["last"]["at"],30)
        self.assertEqual(score["native"]["best"]["at"],32)

    def test_unchanged_reference_cohort(self):
        base = dict(cut="full",rule="best",stratum="36",unit="K",shared_cost=4.,physical=5.)
        a,b = heat_cohorts([dict(base,initial=True,ok=True,shared_ok=True),
                            dict(base,initial=False,ok=False,shared_ok=True)])
        self.assertEqual((a["joint"],a["delta_K"],b["shared_only"],b["delta_K"]),(1,-1.,1,None))


if __name__=="__main__":
    unittest.main()

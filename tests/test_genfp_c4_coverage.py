import unittest

import numpy as np

from experiments.baselines.consolidate_coverage import compare, initially_ok, state
from experiments.baselines.lp_admission import certified, prices, violation


class CoverageTest(unittest.TestCase):
    def test_required_initial_state(self):
        self.assertTrue(initially_ok(dict(feasible0="1",initial_ok="True")))
        self.assertFalse(initially_ok(dict(initial="False")))
        with self.assertRaises(AssertionError):
            initially_ok({})
        with self.assertRaises(AssertionError):
            initially_ok(dict(feasible0="0",initial="True"))

    def test_feasible_and_improved_are_distinct(self):
        self.assertEqual(state(dict(ok="True",win="False",cost="0")), (True,False,0.))
        with self.assertRaises(AssertionError):
            state(dict(ok="False",win="True"))

    def test_common_support_per_graph(self):
        data=[]
        for i,graph in enumerate(("a","a","b","c")):
            for method,seed,cost in (("MD","-",1.),("shared-v1","0",.5 if graph=="a" else 2.),
                                     ("shared-v1","1",.5 if graph=="a" else 2.)):
                data.append(dict(case=str(i),graph=graph,method=method,seed=seed,cap=16,
                                 initial=True,phase="public",task="M-M",cost=cost,
                                 ok=graph!="c" or method=="MD"))
        result,=compare(data)
        self.assertEqual(result["common"],6)
        self.assertEqual(result["graphs"],2)
        self.assertEqual(result["other_only"],2)
        self.assertAlmostEqual(result["shared_minus_other"],0.)

    def test_packing_covering_not_the_same_objective(self):
        a=np.array([[1.,1.,0.],[1.,0.,1.]])
        for packing,expected in ((True,2.),(False,1.)):
            x,y,err,gap=certified(a,packing)
            self.assertAlmostEqual(x.sum(),expected)
            self.assertAlmostEqual(y.sum(),expected)
            self.assertLess(max(err,gap),1e-7)
            records=list(prices(a,packing))
            self.assertEqual([k for k,_ in records],[1,4,8,16])
            self.assertTrue(all(violation(a,z,packing)<1e-7 for _,z in records))
            changes=np.diff([z.sum() for _,z in records])
            self.assertTrue((changes*(1 if packing else -1)>=0).all())

    def test_all_rows_and_no_artificial_upper_bound(self):
        a=np.array([[.5,0.],[1.,1.]])
        x=np.array([.8,.8])
        self.assertAlmostEqual(violation(a,x,True),.6)
        self.assertAlmostEqual(violation(a[::-1],x,True),.6)
        b=.5*np.eye(2)
        self.assertAlmostEqual(violation(b,np.ones(2),False),.5)
        self.assertAlmostEqual(violation(b,2*np.ones(2),False),0.)

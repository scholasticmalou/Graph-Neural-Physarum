import unittest

import numpy as np
import torch

from experiments.baselines.external_matrix import collect, OUT as INDEX
from experiments.baselines.lp_admission import UPSTREAM
from experiments.baselines.lp_models import graph, pack
from experiments.baselines.lp_scores import quality, repair_function, scale, upstream_repair
from experiments.baselines.verify_lp_external import run


class LPExternalTest(unittest.TestCase):
    def test_active_row_and_column_permutation(self):
        a=np.array([[.2,1.,.4],[.4,.8,.3]])
        z=np.array([3.,-1.,2.])
        order=[2,0,1]
        for packing in (True,False):
            x=scale(a,z,packing)
            self.assertEqual(x[1],0)
            self.assertAlmostEqual((a@x).max() if packing else (a@x).min(),1.)
            np.testing.assert_allclose(scale(a[::-1,order],3*z[order],packing),x[order])

    def test_zero_and_uncovered(self):
        a=.5*np.eye(2)
        for packing in (True,False):
            self.assertIsNone(scale(a,np.zeros(2),packing))
            self.assertEqual(quality(a,None,packing,4.)["ok"],0)
            self.assertEqual(quality(a,np.array([0.,np.nan]),packing,4.)["valid"],0)
            np.testing.assert_array_equal(scale(a,np.ones(2),packing),[2.,2.])
        self.assertIsNone(scale(a,np.array([0.,1.]),False))
        self.assertIsNotNone(scale(a,np.array([0.,1.]),True))

    def test_feasibility_tolerance(self):
        a=np.eye(2)
        for packing in (True,False):
            sign=1 if packing else -1
            for eps,ok in [(1.e-8,1),(2.e-7,0)]:
                r=quality(a,np.array([1.,1.+eps*sign]),packing,2.)
                self.assertEqual(r["ok"],ok)
                self.assertEqual(r["gap"] is None,not ok)

    def test_separate_objective_nodes(self):
        a=np.array([[.4,.0],[.9,.1]])
        b=np.array([[.7]])
        values,rows,cols,_=pack([(a,np.zeros(2)),(b,np.zeros(1))],"cpu")
        x,edges,attr=graph(values,rows,cols)
        cv=("cons","to","vals")
        vc=("vals","to","cons")
        self.assertEqual(x["cons"][:,0].tolist(),[0.,0.,1.,0.,1.])
        self.assertEqual(x["vals"].shape,(3,2))
        self.assertTrue(torch.equal(edges[cv],edges[vc].flip(0)))
        self.assertTrue(torch.equal(attr[cv],attr[vc]))
        self.assertEqual(set(map(tuple,edges[cv].T.tolist())),
                         {(0,0),(1,0),(1,1),(2,0),(2,1),(3,2),(4,2)})

    @unittest.skipUnless((UPSTREAM/"test_gnns.py").exists(),"no pinned upstream")
    def test_upstream_last_row_not_assumed_feasible(self):
        for name in ("gd","gcn"):
            for task in ("packing","covering"):
                packing=task=="packing"
                a=np.array([[.5,0.],[1.,1.]]) if packing else np.eye(2)
                z=np.array([.8,.8]) if packing else np.array([1.,.5])
                fn=repair_function(task,name)
                x=upstream_repair(fn,a,z)
                self.assertEqual(quality(a,x,packing,2.)["ok"],0)
                self.assertEqual(quality(a,scale(a,z,packing),packing,2.)["ok"],1)

    @unittest.skipUnless((INDEX/"index.json").exists(),"no local result archives")
    def test_evidence_isolation(self):
        rows=collect()
        for r in rows:
            if r["evidence"] in ("published_only","interface_only"):
                self.assertNotIn("feasible",r)
                self.assertNotIn("achieved",r)
            elif r["seed"]=="both":
                self.assertEqual(int(r["readings"]),2*int(r["instances"]))
        interface,=[r for r in rows if r["evidence"]=="interface_only"]
        self.assertEqual(interface["method"],"CDU")
        self.assertEqual({r["domain"] for r in rows if r["evidence"]=="measured"},
                         {"LP","micro","wireless","linear","water","thermal"})

    @unittest.skipUnless((INDEX/"index.json").exists(),"no local result archives")
    def test_lp_short_runs_are_not_paper_results(self):
        rows=[r for r in collect() if r["domain"]=="LP"]
        trial=[r for r in rows if r["role"]=="adaptation"]
        paper=[r for r in rows if r["evidence"]=="published_only"]
        self.assertEqual((len(trial),len(paper)),(12,14))
        for r in trial:
            self.assertEqual((r["evidence"],r["training_epochs"]),("short_run_only",8))
            self.assertNotIn("reported_gap_pct",r)
        for r in paper:
            self.assertEqual(r["training_epochs"],10000)
            self.assertNotIn("gap_feasible_pct",r)

    @unittest.skipUnless((INDEX/"index.json").exists(),"no local result archives")
    def test_saved_vectors(self):
        rows=run()
        self.assertEqual(len(rows),8)
        self.assertEqual(sum(r["author_last_only"] for r in rows),15)
        self.assertEqual(sum(r["author_ok"] for r in rows),785)

"""Analytic C1R fixtures only; no real confirmation inputs."""
import unittest
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

import numpy as np
import torch

from experiments.transfer.linear_stress_inputs import grid, peak_xml
from experiments.transfer.linear_stress import setup
from experiments.transfer.report_linear_stress import estimate

GRID = """
mpc.baseMVA = 100;
mpc.bus = [
 10 3 0 0 0;
 25 1 75 0 5;
];
mpc.gen = [
 25 20 0 0 0 0 0 1;
 25 50 0 0 0 0 0 0;
];
mpc.branch = [
 10 25 0 .25 0 0 0 0 2 0 1;
 25 10 0 .50 0 0 0 0 0 0 1;
 25 10 0 .01 0 0 0 0 0 0 0;
];
"""


class Stress(unittest.TestCase):
    def test_equivalent_corridor(self):
        source = Mock()
        source.read_text.return_value = GRID
        g = grid(source)
        self.assertEqual(g["taps"],1)
        self.assertEqual(g["branches"],2)
        self.assertEqual(g["slack_adjust_mw"],60)
        self.assertAlmostEqual(g["raw_scale"],.25)
        np.testing.assert_allclose(g["flows"],[.6])
        np.testing.assert_allclose(g["angles"],[0.,-.15])
        self.assertLess(setup(g,1.5,"grid")[-1]["angle_error"],1.e-12)
        source.read_text.return_value = GRID.replace(".25","-.25")
        self.assertEqual(grid(source)["excluded"],"nonpositive reactance")

    def test_boundary_release(self):
        g = dict(nodes=list(range(5)),edges=[[0,1],[1,2],[2,3],[3,4]],lengths=[1.]*4)
        ds, _, _, info = setup(g,.5,"mixed")
        np.testing.assert_allclose(info["terminal_loads"], [0.,1.,-1.,0.])
        self.assertEqual(ds.top.fixed.tolist(),[[True,False,False,True,False]])
        self.assertLess(info["flow_error"],1.e-12)

    def test_guard_visibility(self):
        g = dict(nodes=list(range(7)),edges=[[i,i+1] for i in range(6)],
                 lengths=[1.]*6,coords=[[i,0] for i in range(7)])
        ds,task,guard,_ = setup(g,1.,"function")
        self.assertFalse(ds.service.mask[:5].any())
        self.assertTrue(ds.service.mask[5:].any(1).all())
        self.assertTrue(guard.mask.any(1).all())
        obs = ds.observe(ds.initial,reference=False)
        _,margin,ok = task.score(obs,obs)
        self.assertFalse(ok.any())
        torch.testing.assert_close(margin[5:], torch.full_like(margin[5:],.0200001))

    def test_lexicographic_ties(self):
        body = "".join(f"<demand><source>{s}</source><target>z</target><demandValue>{v}</demandValue></demand>"
                       for s,v in [("c",1),("b",5),("a",5),("z",6)])
        doc = ET.fromstring(f'<network xmlns="http://sndlib.zib.de/network"><demands>{body}</demands></network>')
        with patch("xml.etree.ElementTree.parse", return_value=doc):
            self.assertEqual(peak_xml(None),(-5.,"a","z"))

    def test_repeated_source(self):
        rows = [dict(family="SNDlib",cluster=i,v=int(i>0)) for i in range(25)]
        rows += [rows[0]]*3
        avg,lo,hi = estimate(rows,lambda r:r["v"],False)
        self.assertAlmostEqual(avg,24/25)
        self.assertLess(lo,avg)
        self.assertLessEqual(avg,hi)


if __name__ == "__main__":
    unittest.main()

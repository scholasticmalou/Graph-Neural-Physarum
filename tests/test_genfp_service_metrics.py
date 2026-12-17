"""U15 service ledgers: counterexamples for look-ahead, service and charging."""
import unittest

import numpy as np

from experiments.baselines.service_metrics import score
from experiments.transfer.report_service_stress import cluster_estimate, witnesses


def trace(n=16):
    j = np.full((n,1),10.)
    ok = np.ones_like(j,dtype=bool)
    return dict(cost=j,ok=ok,success=~ok,accepted=ok.copy(),objects=np.ones_like(j),
                net=0*j,gap=0*j,count=0*j,travel=0*j,worst=-np.ones_like(j))


def at(s,method="shared0",ref=False):
    return {(v["cut"],v["selection"]):v for v in score([{"objects":"1"}],method,s,ref)}


class Ledger(unittest.TestCase):
    def test_no_feasible_return(self):
        s = trace()
        s["ok"][:] = False
        s["gap"][:] = 2.
        r = at(s)
        best = r["16","best"]
        self.assertIsNone(best["cost"])
        self.assertIsNone(best["at"])
        self.assertFalse(best["held"])
        self.assertFalse(best["relapsed"])
        self.assertEqual(r["full","last"]["gap_sum"],30.)

    def test_recovered_but_no_cost_improvement(self):
        s = trace()
        s["ok"][:4] = False
        s["cost"][4:] = 12.
        r = at(s)
        self.assertFalse(r["4","last"]["reached"])
        best = r["16","best"]
        self.assertEqual(best["first"],4)
        self.assertTrue(best["ok"] and best["held"])
        self.assertFalse(best["win"])

    def test_reject_vs_lose(self):
        s = trace()
        s["ok"][2:5] = False
        s["accepted"][2:5] = False
        s["cost"][2:5] = 1.
        s["sensor"] = s["other"] = ~s["ok"]
        s["sensor_temp"] = s["cost"]
        a = at(s,method="BT")["16","last"]
        self.assertTrue(a["held"])
        self.assertFalse(a["cooled_but_lost"])
        self.assertEqual(a["rejected"],3)
        s["accepted"][:] = True
        b = at(s)["16","last"]
        self.assertEqual((b["losses"],b["failed_steps"]),(1,3))
        self.assertFalse(b["held"])
        self.assertTrue(b["ok"] and b["relapsed"] and b["cooled_but_lost"])

    def test_reference_budget(self):
        a = at(trace(),ref=True)
        self.assertEqual(a["2","best"]["complete"],4)
        self.assertEqual(a["16","best"]["complete"],31)
        b = at(trace(31),"MD",True)
        self.assertEqual(b["16","best"]["complete"],16)
        self.assertEqual(b["full","best"]["loaded"],31)

    def test_last_failure_is_not_the_best(self):
        s = trace()
        s["cost"][2] = 3.
        s["success"][2] = True
        s["ok"][-1] = False
        r = at(s)
        self.assertEqual(r["16","best"]["at"],2)
        self.assertTrue(r["16","best"]["win"])
        self.assertFalse(r["16","last"]["ok"])
        self.assertFalse(r["16","best"]["held"])

    def test_eligible_graphs_and_empty_intersection(self):
        def record(label,feasible,cost):
            return dict(case=label,graph=label,cost0=3.,nodes=5,ok=str(feasible),cost=cost)
        a,b,c = record("a",True,2.),record("b",True,1.),record("c",False,"")
        empty = cluster_estimate([(c,c)],False,True)
        self.assertIsNone(empty["delta"])
        scorecard = cluster_estimate([(a,dict(a,cost=1.))]*3+[(b,b),(c,c)],True,True)
        self.assertEqual((scorecard["common"],scorecard["common_graphs"]),(4,2))
        self.assertEqual(scorecard["delta"],.5)

    def test_witnesses_count_cases_not_seeds(self):
        raw = [dict(kind="heat",scope="stress",case="test",graph="G",task="T",label="SP3",
                    gap0=1.,method=m,ok=str(m=="MD"),selection="best",cut="full",initial_ok="False")
               for m in ("shared0","shared1","MD","BT")]
        r, = witnesses(raw)
        self.assertEqual((r["neural"],r["controls"]),(0,1))


if __name__=="__main__":
    unittest.main()

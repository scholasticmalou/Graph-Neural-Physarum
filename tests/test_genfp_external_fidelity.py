import csv
import unittest

import numpy as np

from experiments.baselines.audit_external_fidelity import OUT, selectors, rate_stats
from experiments.baselines.external_matrix import collect


class SelectorTest(unittest.TestCase):
    def test_unpaid_confirmation_and_tie(self):
        c=np.array([20.,10.,3.,3.,1.])
        good=np.array([False,False,True,True,False])
        take=np.array([True,True,False,True,True])
        self.assertEqual(selectors(c,good,take,2),dict(last=1,best=-1,accepted_best=-1))
        self.assertEqual(selectors(c,good,take,3),dict(last=1,best=2,accepted_best=-1))
        self.assertEqual(selectors(c,good,take,6),dict(last=4,best=2,accepted_best=3))

    def test_ineligible_and_missing_outputs_stay_in_denominator(self):
        v=np.array([[[3.,0.,0.],[4.,.1,.2]],[[np.nan]*3]*2,[[4.,.3,.5]]*2])
        stats=rate_stats(v,np.array([True,True,False]))
        self.assertEqual((stats["eligible"],stats["valid_box"],stats["best"],stats["last"]),(2,1,1,0))
        self.assertIsNone(stats["all_rate"])
        self.assertIsNone(stats["possible_rate"])


@unittest.skipUnless((OUT/"audit.json").exists(),"local archive required")
class ArchiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=collect()

    def test_adaptation_and_regime_identity(self):
        capped=[r for r in self.data if r["evidence"]=="task_adaptation"]
        self.assertEqual(len(capped),20)
        for r in capped:
            self.assertIn("adaptation",r["method"])
            self.assertLessEqual(int(r["calls_max"]),int(r["budget"].split()[0]))
            self.assertGreater(int(r["primary_updates"]),0)
        self.assertFalse(any(r["role"]=="adaptation" and r["evidence"]=="measured" for r in self.data))
        self.assertEqual(sum(r["evidence"]=="solver_stop" for r in self.data),10)
        self.assertEqual(sum(r["evidence"]=="scale_diagnostic" for r in self.data),4)

    def test_no_endpoint_credit_beyond_cut(self):
        with (OUT/"transport_cases.csv").open() as f:
            events=[r for r in csv.DictReader(f) if r["method"]=="FSNet" and r["task"]=="M-event"]
        self.assertEqual(len(events),446)
        self.assertEqual([sum(int(r[k]) for r in events) for k in
            ("cap_last_ok","cap_best_ok","run_last_ok")],[350,361,420])
        later=[r for r in events if r["cap_best_ok"]!=r["cap_accepted_best_ok"]]
        self.assertEqual(len(later),11)
        self.assertTrue(all(r["cap_best_status"]=="confirmed_later" for r in later))

    def test_wireless_repair_is_not_original_algorithm(self):
        radio=[r for r in self.data if r["domain"]=="wireless"]
        self.assertFalse(any("pinet" in r["method"].lower() for r in radio))
        self.assertEqual(sum(r["evidence"]=="solver_replay" for r in radio),4)
        self.assertEqual(sum(r["evidence"]=="projection_control" for r in radio),2)
        for r in radio:
            if r["evidence"]=="interface_only":
                self.assertNotIn("feasible",r)
            elif r["evidence"] in ("projection_control","solver_replay","posthoc_repair"):
                self.assertFalse(r["all_512_last_rate"])
            elif r["method"]=="WMMSE-ADMM":
                self.assertTrue(r["all_512_last_rate"])
                self.assertEqual(int(r["readings"]),231)

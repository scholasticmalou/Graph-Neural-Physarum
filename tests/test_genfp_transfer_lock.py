"""Test partitioning without accessing any protected samples or loading a model."""
import csv
import hashlib
import json
import unittest

import numpy as np

from experiments.transfer.lock_transfer import LOCK, SPLIT, check_groups, serial_chains


class TransferLock(unittest.TestCase):
    def setUp(self):
        with SPLIT.open(encoding="utf8") as f:
            self.rows = list(csv.DictReader(f))
        self.lock = json.loads(LOCK.read_bytes())

    def test_signed_partition(self):
        self.assertEqual(self.lock["split_sha256"],hashlib.sha256(SPLIT.read_bytes()).hexdigest())
        self.assertEqual(self.lock["groups"],check_groups(self.rows))
        self.assertFalse(self.lock["evaluation_enabled"])
        self.assertFalse(self.lock["extensions_enabled"])
        self.assertEqual(self.lock["order"],["four_domain_comparisons","N-1","multi-demand"])
        self.assertEqual({v["cluster"] for v in self.rows if v["partition"]=="candidate"},
                         {"water:kl","micro:fadu"})

    def test_same_topology_different_load_must_stay_together(self):
        cases=[r for r in self.rows if r["id"] in ("SNDlib:norway","SNDlib:sun")]
        self.assertEqual(len(cases),2)
        self.assertNotEqual(cases[0]["sha256"],cases[1]["sha256"])
        self.assertEqual(cases[0]["cluster"],cases[1]["cluster"])
        cases[0]["partition"]="candidate"
        with self.assertRaises(ValueError):
            check_groups(cases)

    def test_no_copy_or_accidental_release(self):
        v=self.rows[0]
        for extra in (dict(v,id="dup",cluster="other"),dict(v,id="dup",score_access="enabled"),v):
            with self.assertRaises(ValueError):
                check_groups([v,extra])

    def test_flow_chain_ends_at_boundary_or_branch(self):
        e=[(1,2),(2,3),(3,4),(4,5),(4,6)]
        targets=np.array([1,1,1,1,0],dtype=bool)
        gaps=np.array([0,1,1,0,0],dtype=bool)
        a=serial_chains(e,[],targets,gaps)
        self.assertEqual((a["chains"],a["target_chains"],a["failed_chains"]),(3,2,1))
        b=serial_chains(e,[3],targets,gaps)
        self.assertEqual((b["chains"],b["target_chains"],b["failed_chains"]),(4,3,2))


if __name__=="__main__":
    unittest.main()

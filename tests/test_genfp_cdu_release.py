"""The author run must finish before the independent 512-channel benchmark opens."""
import unittest
import numpy as np

from experiments.coordination.cdu_final_score import measure, ready


class AuthorRelease(unittest.TestCase):
    def test_intermediate_rejected(self):
        sealed=dict(stage="trained",completed=2000,dual_updates=16000,primal_updates=20224)
        self.assertTrue(ready(sealed))
        for field in ("completed","dual_updates","primal_updates"):
            self.assertFalse(ready({**sealed,field:sealed[field]-1}))
        self.assertFalse(ready(dict(sealed,stage="training")))
        self.assertFalse(ready({"stage":"failed"}))

    def test_paid_prefix_does_not_include_future_points(self):
        scores=np.zeros((3,7,3))
        scores[:,:,0]=4.
        scores[:,:,1:]=.1
        scores[0,1,2]=0
        scores[1,6,2]=1.e-8
        a,b,c=measure(scores,np.array([True,True,False]))
        self.assertEqual((a["best"],b["best"],c["best"]),(0,1,2))
        self.assertEqual((a["last"],b["last"],c["last"]),(0,0,1))
        self.assertEqual(c["possible"],2)
        self.assertEqual(c["total"],3)
        self.assertEqual(c["at_300"],2)

    def test_no_silent_filtering(self):
        bad=np.zeros((3,7,3))
        with self.assertRaises(AssertionError):
            measure(bad,np.array([True,True,False]))
        bad[0,0,0]=np.nan
        with self.assertRaises(AssertionError):
            measure(bad,np.ones(3,dtype=bool))

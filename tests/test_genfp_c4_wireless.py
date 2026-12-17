"""C4-W: projection geometry, channel orientation, paid candidates, common support."""
import unittest

import numpy as np
import torch

from experiments.coordination.wireless_external import score
from experiments.coordination.wireless_admm import adjacency, PM, NOISE
from experiments.coordination.wireless_pinet import geometry, rates, split
from experiments.coordination.wireless_compare import returns, paired


class WirelessExternalTest(unittest.TestCase):
    def test_orientation_and_units(self):
        h=np.zeros((1,100,100))
        i=np.arange(100)
        h[:,i,i]=8.
        h[0,3,77]=30.
        a=adjacency(h)
        self.assertAlmostEqual(float(a[0,103,77]*PM/NOISE),30.)
        self.assertEqual(float(a[0,177,3]),0.)
        x=torch.ones(1,100,dtype=torch.double)
        r=rates(torch.from_numpy(h),x)
        self.assertAlmostEqual(float(r[0,3]),np.log2(1+8/31))
        self.assertAlmostEqual(float(r[0,77]),np.log2(9))
        s=score(h,x.numpy()[:,None])
        self.assertAlmostEqual(s[0,0,0],float(r.mean()))
        self.assertAlmostEqual(s[0,0,2],1.5-float(r[0,3]))

    def test_affine_service_and_exact_box(self):
        rng=np.random.default_rng(44)
        h=torch.tensor(rng.uniform(0,.04,(3,100,100)),dtype=torch.double)
        h.diagonal(dim1=1,dim2=2).fill_(9.)
        x=torch.tensor(rng.random((3,100)),dtype=torch.double)
        a,b=geometry(h)
        mask=(a@x.unsqueeze(-1)).squeeze(2)>=b
        self.assertTrue(torch.equal(mask[:,:50],rates(h,x)[:,:50]>=1.5))
        self.assertTrue(mask[:,50:].all())

    def test_projection_no_interference(self):
        h=6.*torch.eye(100,dtype=torch.double)[None]
        x=torch.full((1,100),.1,dtype=h.dtype)
        expected=x.clone()
        expected[:,:50]=(2**1.5-1)/6.
        for y in split(x,*geometry(h)).values():
            torch.testing.assert_close(y,expected,rtol=1e-8,atol=1e-10)

    def test_first_paid_and_retain(self):
        trajectory=np.array([[[2.,0.,0.],[4.,0.,.3],[3.,0.,0.]],
                             [[4.,0.,.5],[3.,0.,.4],[2.,0.,.1]]])
        np.testing.assert_equal(returns(trajectory,2)[0],[2.,np.nan])
        np.testing.assert_equal(returns(trajectory,3)[1],[3,-1])
        np.testing.assert_equal(returns(trajectory,16)[0],[3.,np.nan])

    def test_exclude_mutual_failure_and_miss(self):
        a=np.array([3.,2.,np.nan,np.nan])
        b=np.array([2.5,np.nan,3.1,np.nan])
        result=paired(16,"a","b",a,b,np.arange(4),np.ones((4,4)))
        self.assertEqual(result["common"],1)
        self.assertEqual(result["gained"],1)
        self.assertEqual(result["lost"],1)
        self.assertAlmostEqual(result["rate_delta"],.5)

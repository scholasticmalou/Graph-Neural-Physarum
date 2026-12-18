"""C7 root and VJP checks independent of the training panel."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

with patch.object(sys,"path",[str(Path(__file__).resolve().parents[1]/"experiments/coordination"),*sys.path]):
    from c7_equal import equalize,mass,c


class EqualTest(unittest.TestCase):
    def setUp(self):
        rng=torch.Generator().manual_seed(17)
        def random(*shape):
            return torch.rand(shape,generator=rng,dtype=torch.double)
        self.x=.5+.5*random(8,100)
        self.m=random(8,50)*.4-.1
        self.f=.003*random(8,50,100)
        self.f.diagonal(dim1=1,dim2=2).zero_()
        self.cap=torch.cat([self.m.relu(),self.x[:,50:]],1)
        self.fixed=(self.x,self.m,self.f,self.cap)
        self.base=random(8,100)-.5+torch.linspace(-4,4,8)[:,None]
        self.d=random(8,100)*4-2

    def test_executed_not_just_logit(self):
        b,d=self.base,self.d
        l=equalize(b,d,*self.fixed)
        before,after=[mass(v,*self.fixed) for v in (b,l)]
        torch.testing.assert_close(before,after,atol=1e-9,rtol=0)
        self.assertTrue(before.max()>10 and before.min()<10)
        p,q=[c.settle(self.x,self.m,self.f,v.sigmoid(),'B')[0] for v in (b,l)]
        torch.testing.assert_close(p.sum(1),q.sum(1),rtol=0,atol=1e-9)
        self.assertGreater(float((p-q).abs().max()),.01)
        torch.testing.assert_close(l,equalize(b,d+5,*self.fixed),rtol=0,atol=1e-10)

    def test_implicit_projection(self):
        d=self.d.requires_grad_()
        l=equalize(self.base,d,*self.fixed)
        dm=torch.autograd.grad(mass(l,*self.fixed).sum(),d,retain_graph=True)[0]
        self.assertLess(float(dm.abs().max()),1e-10)
        diff=torch.autograd.grad((l*self.x).sum(),d)[0]
        self.assertLess(float(diff.sum(1).abs().max()),1e-10)
        self.assertTrue(torch.isfinite(diff).all())

    def test_flat_inventory(self):
        d=self.d.requires_grad_()
        out=equalize(self.base,d,*(t*0 for t in self.fixed))
        self.assertTrue(torch.equal(out,self.base))
        self.assertTrue(torch.equal(torch.autograd.grad(out.sum(),d)[0],d*0))

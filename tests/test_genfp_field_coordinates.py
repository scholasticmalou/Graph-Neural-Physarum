"""Field alias, invertibility and boundary behavior without the training archives."""
import unittest

import torch

from src.genfp_functional import TransportPair, DriveProposal
from src.genfp_goal import GoalPair, ModulatedDrive
from src.genfp_field_coordinates import COORDINATES, EPSILON, FieldDrive, field_coordinates


class FieldCoordinates(unittest.TestCase):
    def setUp(self):
        self.bounds=torch.tensor([[97.,98.,103.,101.,101.,100.],
                                  [175.,50.,25.,125.,125.,100.]],dtype=torch.float64)
        d0=100-self.bounds
        self.x=torch.ones_like(d0)/6
        self.live=self.x.bool()
        self.signals=GoalPair(d0+10,d0+10,d0,d0,torch.zeros(2,dtype=d0.dtype))

    def test_equal_inputs_with_opposite_optima(self):
        a,b,c=[field_coordinates(self.signals,self.x,self.live,name) for name in COORDINATES]
        torch.testing.assert_close(a[0][0,:2],a[0][1,:2],rtol=0,atol=1.e-14)
        torch.testing.assert_close(a[2],torch.full_like(a[2],5/13))
        self.assertGreater((b[0][0,:2]-b[0][1,:2]).abs().max(),.3)
        self.assertLess(c[0][0,0,0]*c[0][1,0,0],0.)
        for t in (.01,.3,.7):
            k=torch.ones_like(self.x)
            k[:,0]+=t
            k[:,1]-=t
            u=(60+(k*self.bounds).sum(1))/k.sum(1)
            torch.testing.assert_close(u,u.new_tensor([110-t/6,110+125*t/6]))

    def test_shared_signed_round_trip(self):
        self.addCleanup(torch.set_rng_state,torch.get_rng_state())
        torch.manual_seed(37)
        x=torch.rand((5,20),dtype=torch.float64).softmax(1)
        positive=torch.rand_like(x)+.001
        d,d0=torch.randn_like(x),torch.randn_like(x)
        t=TransportPair(positive*d,d,positive*d0,d0)
        z,old,r=field_coordinates(t,x,x.bool(),"shared")
        signed,p,m=field_coordinates(t,x,x.bool(),"signed")
        self.assertTrue(torch.equal(old,p) and torch.equal(r,m))
        chi,h,f,_=signed.unbind(-1)
        a=(1-EPSILON)*chi
        torch.testing.assert_close(((1+a)*(h+f)+EPSILON*chi)/(1-a),z[...,0])
        torch.testing.assert_close(signed[...,1:],z[...,1:])

    def test_zero_load_limit(self):
        for mode in COORDINATES:
            x=self.x.clone().requires_grad_(True)
            d=torch.zeros_like(x,requires_grad=True)
            z,_,r=field_coordinates(TransportPair(d,d,d,d),x,self.live,mode)
            self.assertTrue((z==0.).all() and (r==0.).all())
            grads=torch.autograd.grad(z.sum()+r.sum(),(d,x))
            self.assertTrue(all(g.isfinite().all() for g in grads))

    def test_prior_unchanged(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(921)
            baseline=ModulatedDrive(DriveProposal(),True).double()
            with torch.no_grad():
                baseline.prior.net[-1].weight.normal_()
            y=baseline(self.signals,self.x,self.live)
            for mode in COORDINATES:
                head=FieldDrive(baseline,mode)
                self.assertTrue(torch.equal(head(self.signals,self.x,self.live),y))
                self.assertEqual(sum(p.numel() for p in head.parameters() if p.requires_grad),97)


if __name__=="__main__":
    unittest.main()

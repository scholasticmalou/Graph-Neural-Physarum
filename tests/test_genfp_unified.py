"""Small-device checks independent of the archived experiment package."""
import unittest

import torch

from src.genfp_execution import _Balance
from src.genfp_functional import TransportPair, drive_features
from src.genfp_goal import condition, ModulatedDrive
from src.genfp_response import Equilibrium, Field, Objects, Response
from src.genfp_unified import GenFP
from src.material_coordinates import MaterialCoordinates
from src.physical_observables import PreparedTopology


def star(amount=0., leak=0., objects=True, swap=False):
    # A free node, three fixed nodes, common injection 3 and budget 3.
    k=torch.tensor([[1.+amount,1.-amount,1.]],dtype=torch.float64)
    x=k/3
    edge=torch.ones_like(k,dtype=torch.bool)
    bc=torch.tensor([[False,True,True,True]])
    top=PreparedTopology(torch.tensor([[[0,0,0],[1,2,3]]]),edge,torch.ones_like(bc),bc,~edge)
    fixed=k.new_tensor([[2.,0.,4.] if swap else [0.,2.,4.]])
    base=(fixed*k).sum(1,True)
    p=torch.cat([(base+3)/(3+leak),fixed],1)
    zero=torch.cat([base/(3+leak),fixed],1)
    d,d0=p[:,:1]-p[:,1:],zero[:,:1]-zero[:,1:]
    r=Response(top,k,k/x,k/x,d,leak=leak*top.free)
    pair=TransportPair(k*d,d,k*d0,d0)
    limits=Objects(False,top.free&objects,torch.full_like(p,3.),torch.ones_like(p),-1.)
    chart=MaterialCoordinates(torch.ones_like(x),k.new_tensor([3.]),edge,1.,.2,2.)
    return Equilibrium(top,limits,Field(k*d,p),pair,r,~edge),x,chart


class UnifiedChecks(unittest.TestCase):
    def test_crossed_preferences_and_functional_derivative(self):
        for swap in (False,True):
            eq,x,_=star(swap=swap)
            s=-1 if swap else 1
            high,low=[star(e,swap=swap)[0] for e in (.3,-.3)]
            def energy(z):
                return (z.state.q*z.transport.drop).sum().item()
            self.assertAlmostEqual(energy(low)-energy(high),-8*s*.3)
            self.assertAlmostEqual(float(low.state.p[0,0]-high.state.p[0,0]),4*s*.3/3)
            r=eq.response
            b=r.pulse(x.new_tensor([[1.,-1.,0.]])/3)
            delta,=r.forward(b)
            for w in (0.,.25,.5,.75,1.):
                e=condition(eq,w,x.new_tensor([[.1,0.,0.,0.]]))
                self.assertAlmostEqual(e.slope(b,delta).item(),s*(w*4/11-(1-w)/15))

    def test_only_early_changes_the_proposal(self):
        eq,x,co=star(objects=False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(23)
            net=GenFP().double()
            net.drive=ModulatedDrive(net.drive,True).double()
        with torch.no_grad():
            net.drive.residual[-1].weight[:,8:]=.2
            for early in (True,False):
                net.drive.early=early
                def propose(w):
                    return net(condition(eq,w,x.new_tensor([[.1,0.,0.,0.]])),co,x)[2]["s"]
                self.assertEqual(torch.equal(propose(0.),propose(1.)),not early)
        with self.assertRaises(ValueError):
            condition(eq,1.1,eq.state.p)

    def test_same_state_opposite_goals(self):
        for step in (.01,.125,.375,.75):
            eq,_,_=star(step)
            power=float((eq.state.q*eq.transport.drop).sum())
            self.assertAlmostEqual(power,11.+4*step-4*step**2/3)
            self.assertGreater(power,11.)
            self.assertAlmostEqual(float(eq.state.p[0,0]),3.-2*step/3)
            self.assertLess(float(eq.state.p[0,0]),3.)

    def test_leaking_node_and_transpose(self):
        eq,x,_=star(leak=.2)
        r=eq.response
        d=x.new_tensor([[1.,-1.,0.]])/3
        b=r.pulse(d)
        delta,=r.forward(b)
        h=1e-5
        v,w=star(h,.2)[0],star(-h,.2)[0]
        for name in ("p","q"):
            z=(getattr(v.state,name)-getattr(w.state,name))/(2*h)
            torch.testing.assert_close(z,getattr(delta,name),atol=1e-9,rtol=1e-8)
        weights=eq.service.mask.double()
        score=eq.service.pull(r,weights,eq.estimate(delta),eq.state)
        torch.testing.assert_close((score*b).sum(1),-delta.p[:,0])

    def test_projection_vjp(self):
        vals=[torch.tensor([v],dtype=torch.float64,requires_grad=True) for v in
              ((.22,.33,.45),(.38,.25,.37),(.1,-.5,.75))]
        self.assertTrue(torch.autograd.gradcheck(_Balance.apply,tuple(vals)))
        self.assertTrue(torch.equal(_Balance.apply(vals[0],vals[0],vals[2]),vals[0]))

    def test_degenerate_fields(self):
        eq,x,_=star()
        q=eq.state.q
        z=torch.zeros_like(q)
        for pair in (TransportPair(q,q,q,q),TransportPair(q,q,z,z),TransportPair(z,z,z,z)):
            features,r=drive_features(pair,x,eq.top.edge_mask)
            self.assertTrue(features.isfinite().all())
            self.assertEqual(float(r.max()),0.)

    def test_memory_and_empty_objects(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(46)
            net=GenFP().double()
        for active in (False,True):
            eq,x,co=star(objects=active)
            y,h,obs=net(eq,co,x)
            co.require_feasible(y)
            self.assertEqual(h.hidden.shape,(1,3,32))
            self.assertEqual(eq.response.calls,dict(reference=0,forward=4,transpose=2))
            self.assertTrue(torch.isfinite(h.hidden).all())
            if not active:
                self.assertEqual(float(obs["credit"].detach().abs().sum()),0.)
            net.zero_grad()
            y[0,0].backward()
            self.assertTrue(all(v.grad is not None and torch.isfinite(v.grad).all() for v in net.parameters()))


if __name__=="__main__":
    unittest.main()

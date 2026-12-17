"""C3 continuation invariants and off-domain algebra used only in the design notes."""

import unittest

import numpy as np
import torch

from experiments.coordination.c3_opportunity import factors
from experiments.coordination.decision_audit import paired_gains
from experiments.coordination.delayed import relay, run as delayed_run
from experiments.coordination.policy_c3 import Coordinator, mv
from experiments.coordination.reachable import reach, misalign, run as reach_run
from experiments.coordination.refresh_policy import Refresh
from experiments.coordination.response_price import credit, run
from experiments.coordination.value_credit import run as original
from experiments.coordination.verify_delayed import earliest_lock


class TestOpportunity(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.rng = np.random.default_rng(718)
        self.h = torch.from_numpy(np.stack([dict(paired_gains(self.rng))[2000] for _ in range(6)]))

    def test_exact_account(self):
        s = Refresh(self.h)
        x = torch.ones((6,100),dtype=torch.double)
        obs = s.observe(x)
        cap, (d, _, _), z = factors(s,x,obs)
        m = obs[2]
        need = s.u*obs[0][:,:s.count]
        improvement = ((-m).relu()-(-s.observe(x+d)[2]).relu())/need
        a = credit(m,z,need)
        share = mv(s.k.transpose(1,2),a)*d
        torch.testing.assert_close(share.sum(1),improvement.sum(1))
        self.assertTrue((share>=-1e-12).all())
        self.assertTrue((a[m>=0]==0).all())
        covered = reach(m,z,cap)
        possible = s.observe(x-cap)[2]
        bad = m<0
        torch.testing.assert_close(covered[bad], 1-(-possible[bad]).relu()/(-m[bad]))
        self.assertTrue((covered[~bad]==1).all())

    def test_zero_and_nonzero(self):
        m = torch.tensor([-.1,-.1,-.1,.1,0.],dtype=torch.double)
        z = torch.tensor([0.,.2,.01,-.1,.1],dtype=torch.double,requires_grad=True)
        a = credit(m,z,torch.ones_like(m))
        torch.testing.assert_close(a,m.new_tensor([0.,.5,1.,0.,0.]))
        self.assertTrue(torch.isfinite(torch.autograd.grad(a.sum(),z)[0]).all())

    def test_delayed_release_is_not_impossibility(self):
        # Target 1 can only gain after target 2 has acquired room to retreat.
        k = torch.tensor([[1.,-1.,0.],[0.,1.,-.5]],dtype=torch.double)
        x = k.new_ones(3)
        m = k@x-k.new_tensor([.2,.5])
        cap = torch.cat((m.relu(),x[2:]))
        self.assertEqual(reach(m[None,:],(-k@cap)[None,:],cap[None,:])[0,0],0.)
        m = m+k@k.new_tensor([0.,0.,-.4])
        self.assertAlmostEqual(m[1].item(),.2)
        torch.testing.assert_close(m+k@k.new_tensor([0.,-.2,0.]),torch.zeros_like(m))

    def test_new_credit_does_not_depend_on_object_units(self):
        scene = Refresh(self.h)
        x = torch.ones_like(scene.direct)
        obs = scene.observe(x)
        _,_,z = factors(scene,x,obs)
        m,required = obs[2],scene.u*obs[0][:,:scene.count]
        factor = torch.logspace(-2,2,scene.count,dtype=torch.double)
        old = mv(scene.k.transpose(1,2),credit(m,z,required))
        new = mv((scene.k*factor[None,:,None]).transpose(1,2),
                 credit(m*factor,z*factor,required*factor))
        torch.testing.assert_close(old,new)

    def test_scramble_only_violations(self):
        m = torch.tensor([[1.,-2.,1.,-1.],[-1.,0.,1.,1.]])
        a = torch.tensor([[1.,.1,1.,.9],[.5,1.,1.,1.]])
        shuffled = misalign(a,m)
        torch.testing.assert_close(shuffled[1],a[1])
        torch.testing.assert_close(shuffled[0],a.new_tensor([1.,.9,1.,.1]))
        torch.testing.assert_close(shuffled.sort(1).values,a.sort(1).values)

    def test_no_call_when_fully_served(self):
        h = self.h.clone()
        h.diagonal(dim1=1,dim2=2).mul_(1e8)
        x = torch.ones(h.size(0),h.size(1),dtype=h.dtype)
        model = Coordinator().double()
        with torch.no_grad():
            model.read[-1].weight.fill_(.03)
            expected = original(h,x,"use_post_net",model)
            self.assertGreater(expected[:,:,:50].min().item(),1.5)
            for runner,mode in ((reach_run,"help"),(run,"both"),(run,"credit")):
                torch.testing.assert_close(runner(h,x,mode,model),expected,atol=1e-10,rtol=0.)

    def test_relay_is_causal_and_zero_without_unmet_need(self):
        required = self.h[:,0,:50].abs()+1.
        m = torch.ones_like(required)
        prev = torch.ones_like(required)
        self.assertEqual(relay(m,m,required,prev).count_nonzero().item(),0)
        m[:,0] = -1.
        seen = relay(m,torch.zeros_like(m),required,prev)
        torch.testing.assert_close(seen,1/(1+required))
        self.assertTrue((required*seen<=1).all())
        self.assertEqual(relay(m,m,required,prev*0).count_nonzero().item(),0)

    @torch.no_grad()
    def test_relay_preserves_pairing_and_first_step(self):
        model = Coordinator().double()
        model.read[-1].weight.fill_(.1)
        x = torch.ones_like(self.h[:,:,0])
        d2 = run(self.h,x,"credit",model,trace=True)[1]
        actual = delayed_run(self.h,x,"relay",model,trace=True)[1]
        off = delayed_run(self.h,x,"off",model,trace=True)[1]
        torch.testing.assert_close(actual[:,:2],d2[:,:2],rtol=0,atol=1e-12)
        torch.testing.assert_close(off,d2,rtol=1e-8,atol=1e-9)
        deadline = earliest_lock(self.h.numpy(), actual.numpy())
        final = Refresh(self.h).observe(actual[:,-1])[1][:,:50].amin(1)
        np.testing.assert_array_equal(deadline>15,(final>=1.5-1e-8).numpy())
        p = np.r_[self.rng.permutation(50),50+self.rng.permutation(50)]
        shuffled = delayed_run(self.h[:,p][:,:,p],x[:,p],"relay",model,trace=True)[1]
        torch.testing.assert_close(shuffled,actual[:,:,p],rtol=1e-8,atol=1e-9)

    def test_rank_one_design_identities(self):
        rows = self.rng.normal(size=(7,4))
        m = np.eye(4) + rows.T@rows
        a,c = self.rng.normal(size=(2,4))
        t = .4
        y = m + t*np.outer(a,a)
        d = t*a@np.linalg.solve(m,a)
        np.testing.assert_allclose(np.linalg.slogdet(y)[1]-np.linalg.slogdet(m)[1],np.log1p(d))
        np.testing.assert_allclose(c@np.linalg.solve(m,c)-c@np.linalg.solve(y,c),
                                   t*(c@np.linalg.solve(m,a))**2/(1+d))


if __name__ == "__main__":
    unittest.main()

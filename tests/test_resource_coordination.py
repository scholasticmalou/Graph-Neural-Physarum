"""Structural checks independent of training archives and all real networks."""
import unittest
import torch
from src.genfp.aligned import AlignedPolicy
from src.genfp.coordination import ResourcePolicy
from src.genfp.resource_frames import lp, wireless, transport
from experiments.baselines.two_domain_data import mv, micro_group, micro


class CoordinationTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(109)
        self.net=AlignedPolicy().double()
        torch.nn.init.normal_(self.net.read[-1].weight,std=.02)
        self.assertEqual(sum(v.numel() for v in self.net.parameters()),5115)

    def test_cold_embedding_and_budget(self):
        old=ResourcePolicy().double()
        torch.nn.init.normal_(old.read[-1].weight)
        self.net.lift(old)
        h=torch.rand(8,6,6,dtype=torch.double)+torch.eye(6)*10
        x=torch.ones((8,6),dtype=torch.double)
        a=b=None
        for _ in range(5):
            f,_=wireless(h,x,3,budget=.3)
            y,a,_=self.net(f,a)
            z,b,_=old(f,b)
            torch.testing.assert_close(y,z)
            self.assertTrue((y>=0).all() and (x>=y).all() and ((x-y).sum(1)<=.3+1e-10).all())
            x=y

    def test_lp_relabel_and_padding(self):
        a=torch.rand(4,8,5,dtype=torch.double)
        rows=torch.ones(4,8,dtype=torch.bool)
        cols=torch.ones(4,5,dtype=torch.bool)
        rows[0,-1]=False
        cols[0,-1]=False
        a=a*rows[:,:,None]*cols[:,None,:]
        rr,cc=torch.randperm(8),torch.randperm(5)
        for s in (1,-1):
            x=cols.double()/cols.sum(1,True)
            ab=cd=None
            for _ in range(4):
                f,y=lp(a,rows,cols,x,s)
                other,_=lp(a[:,rr][:,:,cc],rows[:,rr],cols[:,cc],x[:,cc],s)
                self.assertTrue((s*((a@y[:,:,None]).squeeze(-1)-1))[rows].max()<1e-10)
                x,ab,_=self.net(f,ab)
                z,cd,_=self.net(other,cd)
                torch.testing.assert_close(z,x[:,cc])
                self.assertEqual(x[0,-1].item(),0.)
            y.sum().backward()
            self.assertTrue(all(p.grad.isfinite().all() for p in self.net.parameters()))

    def test_transport_ledger_and_pull(self):
        g=mv.generate_synthetic_microvascular_dataset(num_graphs=2,n_min=22,n_max=22,seed=189420)
        ds,task=micro(micro_group(g),torch.arange(2),torch.tensor([True,False]),torch.zeros(2,dtype=torch.long))
        x=ds.initial.requires_grad_()
        o=ds.observe(x,reference=False)
        eq=task.policy_input(o)
        f,_=transport(ds,x,eq)
        w=f.objects.double()
        service,=torch.autograd.grad((f.margin*w).sum(),x,retain_graph=True)
        centered=service-(service*x).sum(1,True)
        torch.testing.assert_close(f.present(w)[f.valid],centered[f.valid],atol=1e-7,rtol=1e-7)
        count=eq.response.calls['transpose']
        y,state,_=self.net(f)
        ds.chart.require_feasible(y)
        self.assertEqual(eq.response.calls['transpose']-count,4)
        self.assertEqual(eq.response.calls['forward'],2)
        self.assertTrue(torch.isfinite(state.memory).all())


if __name__=='__main__':
    unittest.main()

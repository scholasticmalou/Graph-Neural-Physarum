from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from train_global_convergence import cost_loss, rate, u


def test_head_only_cosine():
    rates=[rate(i) for i in range(384)]
    assert rates[0]==pytest.approx(.0025) and rates[-1]==pytest.approx(.00025)
    assert all(a>b for a,b in zip(rates,rates[1:]))
    assert rates[191]+rates[192]==pytest.approx(.00275)


@pytest.mark.parametrize('device', ['cpu','cuda'])
def test_zero_band_and_pair_terms(device,monkeypatch):
    if device=='cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    v=torch.tensor([.98,1.,1.005,1.019,1.03],dtype=torch.double,device=device,requires_grad=True)
    ref=torch.ones_like(v)
    before=u.c.excess(v,ref)
    assert before.count_nonzero()==1
    cost_loss(v,ref).sum().backward()
    torch.testing.assert_close(v.grad,torch.where(v>1,v.reciprocal(),0.))
    # One common forward tensor isolates the loss change from the hydraulic solver.
    class Graph:
        def slice(self,ix):
            return self
    batch=(None,Graph(),None,None)
    levels=v.new_zeros((4,15,3))
    obj=v.detach()[:4].clone().requires_grad_()
    monkeypatch.setattr(u,'run_pair',lambda *args:(levels,obj,None))
    monkeypatch.setattr(u,'gaps',lambda graph,z:z+.01)
    baseline=obj.detach()[2:]/1.01
    d=torch.zeros_like(levels[:2])
    prior=u.terms(None,batch,d,baseline,False)
    cur=u.terms(None,batch,d,baseline,False,cost_loss=cost_loss)
    assert prior[1]==0 and cur[1]>.009
    torch.testing.assert_close(prior[0],cur[0],atol=0,rtol=0)
    grad,=torch.autograd.grad(cur[1],obj)
    assert grad.isfinite().all() and (grad[:2]==0).all() and (grad[2:]>0).all()

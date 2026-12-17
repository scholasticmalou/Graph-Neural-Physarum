"""The same downstream warning can have different head effects at two boundaries."""
from dataclasses import replace

import pytest
import torch

from src.genfp_service_paths import signals, ServicePaths, ARMS
from src.hanoi_hydraulics import HANOI_COST_COEFF, HANOI_COST_GAMMA, WaterNetworkBatch, solve_hazen_williams
from src.neural_physarum_v2 import uniform_native_shares
from src.physical_observables import observe, prepare_topology
from src.transport_feedback import HydraulicTransportFeedback


def fixture(device):
    def value(x):
        return torch.tensor(x,dtype=torch.float64,device=device)
    pipes=torch.ones((2,3),dtype=torch.bool,device=device)
    length=value([[1200.]*3]*2)
    g=WaterNetworkBatch(
        edge_index=torch.tensor([[[0,1,0],[1,2,3]]]*2,device=device),lengths=length,
        roughness=value([[130.]*3]*2),demands=value([[[0.,.06,.04,.04]],[[0.,.06,0.,.04]]]),
        res_idx=torch.tensor([0,0],device=device),res_head=value([100.,100.]),h_min=value([30.,30.]),
        budget=length.sum(1)*HANOI_COST_COEFF*.45**HANOI_COST_GAMMA,
        node_mask=torch.ones((2,4),dtype=torch.bool,device=device),edge_mask=pipes,
        non_bridge_mask=torch.zeros_like(pipes),res_mask=value([[1,0,0,0],[1,0,1,0]]).bool(),
        res_heads_node=value([[100.,0.,0.,0.],[100.,0.,65.,0.]]))
    top=prepare_topology(g)
    co=HydraulicTransportFeedback(lambda_fail=0.).coordinates(g)
    x=uniform_native_shares(co)
    sol=solve_hazen_williams(co.to_native(x),g)
    b=g.effective_h_min().clone()
    b[:,1]=sol['H'][:,0,1]+.7
    g=replace(g,h_min_node=b,non_bridge_mask=top.admissible_closure)
    return g,top,co,x


@pytest.mark.parametrize('device',['cpu']+(['cuda'] if torch.cuda.is_available() else []))
def test_outlet_boundary(device):
    g,top,co,x=fixture(device)
    obs=observe(x,co,g,top,perturb=True,encoding='bounded',pressure='tangent',keep_hydraulic_pair=True)
    node,edge=signals(obs.service_state,top,'both')
    torch.testing.assert_close(node[0],node[1])
    torch.testing.assert_close(edge[0],edge[1])
    assert edge[:,1,1].min()>.4 and not edge[:,1,0].any()
    assert edge[:,0,0].min()>.4 and not edge[:,0,1].any()
    assert not edge[:,2].any()
    d=x.new_tensor([[0.,1.,-1.]])
    def head(step):
        z=x+d*step
        co.require_feasible(z)
        return solve_hazen_williams(co.to_native(z),g)['H'][:,0,1]
    slopes=[]
    for eps in (1e-5,5e-6):
        slopes.append((head(eps)-head(-eps))/(2*eps))
    torch.testing.assert_close(*slopes,atol=1e-7,rtol=1e-6)
    assert slopes[0][0].abs()<1e-7 and slopes[0][1]<-1.
    print(device,'D',edge[:,1,1].tolist(),'dH1/dx',slopes[0].tolist())
    for arm in ARMS:
        path=ServicePaths(arm,32).to(x)
        assert sum(p.numel() for p in path.parameters())==96
        assert not any(v.any() for v in path(obs.service_state,top))


def test_path_gradient_through_hydraulics():
    g,top,co,x=fixture('cpu')
    z=x.new_zeros((),requires_grad=True)
    def fun(step):
        v=x+step*x.new_tensor([[0.,1.,-1.]])
        obs=observe(v,co,g,top,perturb=True,encoding='bounded',pressure='tangent',keep_hydraulic_pair=True)
        return signals(obs.service_state,top,'both')[1][:,1,1]
    assert torch.autograd.gradcheck(fun,(z,),atol=1e-6,rtol=1e-5)
    assert torch.autograd.grad(fun(z)[1],z)[0].abs()>0

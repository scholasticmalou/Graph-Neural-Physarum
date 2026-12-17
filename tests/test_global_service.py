"""Dimensionless service pooling and differential conditioning."""
import pytest
import torch
from src.genfp_global_service import GlobalService, service_features


@pytest.mark.parametrize("device",["cpu"]+(["cuda"] if torch.cuda.is_available() else []))
def test_service_features(device):
    def values(x):
        return torch.tensor(x,device=device,dtype=torch.float64)
    margin=values([[0.,.3,1.e5,-.8],[1.,1.,1.,1.]]).requires_grad_()
    valid=values([[1,1,0,0],[0,0,0,0]]).bool()
    z=service_features(margin,valid)
    torch.testing.assert_close(z[0,:3],values([0.,0.,.15/(.15**2+.01)**.5]))
    assert not z[1].any()
    jac,=torch.autograd.grad(z[:,1].sum(),margin)
    torch.testing.assert_close(jac,values([[50,0,0,0],[0,0,0,0]]))
    torch.testing.assert_close(service_features(margin.flip(1),valid.flip(1)),z)
    torch.testing.assert_close(service_features(100*margin,valid)[:,1],z[:,1])


@pytest.mark.parametrize("device",["cpu"]+(["cuda"] if torch.cuda.is_available() else []))
def test_broadcast_can_alter_relative_scores(device):
    torch.manual_seed(17)
    service=GlobalService(32).double().to(device)
    gru=torch.nn.GRUCell(32,32).double().to(device)
    edge=torch.randn((2,32),device=device,dtype=torch.double)
    x=torch.tensor([[.2,.1],[-.02,.1]],device=device,dtype=torch.double)
    def diff():
        c=service(x,torch.ones_like(x,dtype=torch.bool))
        return torch.stack([gru(edge+v)[0,0]-gru(edge+v)[1,0] for v in c])
    init=diff()
    assert init[0]==init[1]
    (init[0]-init[1]).backward()
    assert not service.net[0].weight.grad.any()
    assert service.net[2].weight.grad.norm()>0
    torch.optim.SGD(service.parameters(),lr=.01).step()
    assert diff()[0]<diff()[1]

"""Finite-step checks for competition gain and the box-constrained TV claim."""
import pytest
import torch

from src.box_softmax import box_softmax
from src.genfp_competition import CompetitionGain
from src.material_coordinates import MaterialCoordinates


DEVICES=["cpu"]+(["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device",DEVICES)
def test_sorted_prefix_mass_and_movement(device):
    gen=torch.Generator(device=device).manual_seed(1172)
    rand=lambda:torch.rand((64,23),device=device,dtype=torch.double,generator=gen)
    valid=rand()>.15
    valid[:,:3]=True
    x=(rand()+.1)*valid
    x=x/x.sum(1,keepdim=True)
    chart=MaterialCoordinates(valid.double(),torch.ones_like(x[:,0]),valid,1.,.00001)
    chart.lower.copy_(x*rand())
    chart.upper.copy_(x*(1+rand()))
    chart.lower[:,0]=chart.upper[:,0]=x[:,0]
    chart.lower[:,1]=x[:,1]
    chart.upper[:,2]=x[:,2]
    chart.lower[0]=chart.upper[0]=x[0]
    scores=(rand()*6-3).round()
    scores[1]=.25
    index=scores.argsort(1,descending=True)
    prev=x
    tv=x.new_zeros(len(x))
    for strength in (.001,.1,.25,.5,1.,1.5,2.,5.):
        y=box_softmax(x.masked_fill(~valid,1.).log()+strength*scores,chart)
        chart.require_feasible(y)
        prefix=(y-prev).gather(1,index).cumsum(1)
        assert prefix.min()>=-1e-11
        new=.5*(y-x).abs().sum(1)
        assert (new>=tv-1e-11).all()
        assert torch.equal(y[:,0],x[:,0])
        prev,tv=y,new


@pytest.mark.parametrize("device",DEVICES)
def test_rank_preserved_but_donor_changes(device):
    a=torch.tensor([[0.,1.,1.5]],device=device,dtype=torch.double)
    x=torch.ones_like(a)/3
    c=MaterialCoordinates(torch.ones_like(a),torch.ones_like(a[:,0]),a>=0,1.,.001)
    assert box_softmax(x.log()+.5*a,c)[0,1]>x[0,1]>box_softmax(x.log()+2*a,c)[0,1]


@pytest.mark.parametrize("device",DEVICES)
def test_gain_is_masked_and_starts_as_identity(device):
    m=CompetitionGain(3).to(device)
    h=torch.tensor([[[1.,2.,3.],[0.,-1.,2.],[100.,100.,100.]]],dtype=torch.double,device=device)
    mask=torch.tensor([[True,True,False]],device=device)
    assert m(h,mask).item()==1.
    with torch.no_grad():
        m.readout.weight.fill_(.1)
    torch.testing.assert_close(m(h,mask),m(h[:,[1,0]],mask[:,:2]))
    assert 0.<m(h,mask).item()<2.

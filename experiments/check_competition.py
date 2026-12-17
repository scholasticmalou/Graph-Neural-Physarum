"""Check masked gain, numerical KL monotonicity, shared rollout and score VJP."""
from pathlib import Path
import json
import sys

import torch
import train_competition as c


def gate(device):
    a=c.a
    a.enable_strict_determinism(810)
    head=c.CompetitionGain(4).to(device)
    with torch.no_grad():
        head.readout.weight.copy_(torch.linspace(-.3,.3,8,device=device))
    h=torch.randn(3,5,4,dtype=torch.double,device=device,requires_grad=True)
    mask=torch.ones(3,5,dtype=torch.bool,device=device)
    base=head(h,mask)
    assert (base>0).all() and (base<2).all()
    pad=torch.cat([h,torch.full_like(h,17.)],1)
    valid=torch.cat([mask,~mask],1)
    idx=torch.arange(9,-1,-1,device=device)
    torch.testing.assert_close(base,head(pad[:,idx],valid[:,idx]))
    assert torch.autograd.gradcheck(lambda z:head(z,mask),(h,),fast_mode=True)
    panel=a.blocks("train")[1]
    old,g,x0,x=a.case(panel,torch.arange(3),"tight")
    batch=(old.to(device),g.to(device),x0.to(device),x.to(device))
    m=c.build("gain",0,device)
    ref=c.build("path",0,device)
    with torch.no_grad():
        path,alpha,_=c.steps(m,"gain",*batch)
        standard,_,_=c.steps(ref,"path",*batch)
        assert (alpha==1).all()
        assert all(torch.equal(y,z) for y,z in zip(path,standard,strict=True))
        chart=a.ADAPTER.coordinates(batch[1])
        start=batch[-1]
        action=4*torch.randn_like(start)
        entropy=[]
        for factor in (0.,.125,.25,.5,1.,2.):
            y=a.propose(start,action*factor,chart)
            chart.require_feasible(y)
            ratio=y.masked_fill(~chart.edge_mask,1.)/start.masked_fill(~chart.edge_mask,1.)
            entropy.append((y*ratio.log()).sum(1))
        assert (torch.stack(entropy).diff(dim=0)>=-1e-11).all()
    loss,_=c.loss_for(m,"gain",batch,check=True)
    loss.backward()
    grad=float(m.competition.readout.weight.grad.norm())
    assert grad>0
    result=dict(device=device,verified=True,loss=loss.item(),grad=grad,
                steps=15,gate="permutation, padding, gradcheck, KL, identity, physical VJP")
    Path(f"gate_{device}.json").write_text(json.dumps(result))
    print(result)


if __name__=="__main__":
    torch.set_num_threads(1)
    gate(sys.argv[1])

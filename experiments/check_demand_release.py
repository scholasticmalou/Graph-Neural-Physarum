"""Structural and implicit-gradient gate. Run on CPU and CUDA separately."""
from types import SimpleNamespace
import json
import math
from pathlib import Path
import sys

import torch

from src.box_softmax import box_softmax
from src.genfp_demand_release import DemandRelease,settle
from src.material_coordinates import MaterialCoordinates
from src.determinism import enable_strict_determinism


def gate(device):
    enable_strict_determinism(111)
    def t(data):
        return torch.tensor([data],device=device,dtype=torch.double)
    def chart(w):
        return MaterialCoordinates(w,torch.ones_like(w[:,0]),w>0,1.,.001,1.)
    def close(a,b):
        torch.testing.assert_close(a,b,atol=2e-12,rtol=2e-12)
    x=t([1/3]*3+[0])
    c=chart(t([1,1,1,0]))
    p=t([0,.5,0,0])
    b=t([math.log(1.5),0,0,0])
    y,q,hold=settle(x,b,p,c)
    close(y,t([.4,1/3,4/15,0]))
    assert hold.tolist()==[[False,True,False,False]] and y[0,1]==x[0,1]
    close(settle(x,t([math.log(2),0,0,0]),p,c)[0],t([4/9,1/3,2/9,0]))
    perm=torch.tensor([2,0,3,1],device=device)
    close(settle(x[:,perm],b[:,perm],p[:,perm],chart(t([1,1,1,0])[:,perm]))[0],y[:,perm])
    fixed=chart(t([1,1,1,0]))
    fixed.upper[0,0]=fixed.lower[0,0]=x[0,0]
    locked=settle(x,t([2,1,-1,0]),p,fixed)[0]
    assert locked[0,0]==x[0,0]
    for logits in (b,t([4,-5,2,0]),t([0,0,0,0])):
        close(settle(x,logits,0*p,c)[0],box_softmax(x.masked_fill(~c.edge_mask,1.).log()+logits,c))
    stop=t([.1,.2,.3,0]).requires_grad_()
    z=x.clone().requires_grad_()
    out=settle(z,stop,t([1,1,1,0]),c)[0]
    assert torch.equal(out,z)
    dx,db=torch.autograd.grad(out.sum(),(z,stop))
    close(db,t([0]*4))
    close(dx,t([1,1,1,0]))
    # Parameterize x on the simplex; one receiver, one protected and one seller.
    def fn(u,price,width):
        xx=torch.cat((u,1-u.sum(1,keepdim=True),u[:,:1]*0),dim=1)
        return settle(xx,price,width,c)[0]
    params=(t([.30,.32]),t([.9,.15,-.4,0]),t([.15,.5,.18,.1]))
    assert torch.autograd.gradcheck(fn,tuple(a.requires_grad_() for a in params),
                                    eps=1e-6,atol=2e-7,rtol=1e-5)
    for eps in (0.,1e-8,-1e-8):
        edge=t([.5+eps,0,0,0]).requires_grad_()
        a=settle(x,edge,t([.5,.5,.5,0]),c)[0]
        assert torch.isfinite(torch.autograd.grad(a[0,0],edge)[0]).all()
    head=DemandRelease(4).to(device)
    hidden=x.new_zeros((1,4,4))
    top=SimpleNamespace(free=c.edge_mask,edge_mask=c.edge_mask,
                        edge_index=torch.tensor([[[0,1,2,0],[1,2,0,0]]],device=device))
    obs=SimpleNamespace(node=hidden.clone())
    base=t([3.,2.,1.,0.])
    price,width=head(base,hidden,obs,top)
    assert torch.equal(price,base)
    close(width,t([.01,.01,.01,0]))
    obs.node[0,0,0]=-.25
    price,_=head(base,hidden,obs,top)
    assert price[0,0]>3. and price[0,1]==base[0,1]
    close(price-base,t([3*math.tanh(.025),0,3*math.tanh(.025),0]))
    assert torch.autograd.grad(price.sum(),head.head.bias)[0][0]>0
    result=dict(device=device,finite_difference=True,protection=True,deadlock=True,
                saturation_increment=float((price-base).detach()[0,0]),torch=torch.__version__)
    Path(f"gate_{device}.json").write_text(json.dumps(result))
    print(result)


if __name__=="__main__":
    gate(sys.argv[1])

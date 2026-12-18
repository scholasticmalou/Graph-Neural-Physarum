"""Public affine task interfaces. All neural decisions live in coordination.ResourcePolicy."""
import torch
from src.genfp.coordination import Frame,sat


def mv(a,x):
    return torch.bmm(a,x.unsqueeze(-1)).squeeze(-1)


def wireless(h,x,count=50,target=1.5,budget=10.):
    """Normalized receiver-by-transmitter gain, unit noise, independent power boxes."""
    gain=h.diagonal(dim1=1,dim2=2)
    g=h-torch.diag_embed(gain)
    i=1+mv(g,x)
    rate=torch.log1p(gain*x/i)/0.6931471805599453
    own=torch.arange(x.shape[1],device=x.device)[None,:]<count
    own=own.expand_as(x)

    # The control and receiver incidence is explicit, not inferred from learned positions.
    u=(2.**target-1)/gain[:,:count]
    f=u[:,:,None]*g[:,:count]
    k=-f
    k.diagonal(dim1=1,dim2=2).fill_(1.)
    requirement=u*i[:,:count]
    m=x[:,:count]-requirement
    cap=torch.cat((m.relu(),x[:,count:]),1)
    def restrict(v):
        return budget/v.sum(1,True).clamp_min(budget)
    probe=-cap*restrict(cap)
    value=1-torch.log2(1+torch.exp2(-rate))
    cost=mv(g.transpose(1,2),value/i)
    local=torch.stack([gain.log1p()/8,i.log()/6,rate/4,gain/(gain+i),cost.log1p()],2)
    def settle(use):
        draft=cap*use
        room=(m+mv(f,draft)).relu().minimum(x[:,:count])
        raw=torch.cat((use[:,:count]*room,draft[:,count:]),1)
        factor=restrict(raw)
        return x-factor*raw,factor
    return Frame(torch.ones_like(own),torch.ones_like(m,dtype=torch.bool),x,local,m,requirement,
        (target-rate[:,:count]).relu(),rate.mean(1)/3,probe,mv(k,probe),
        lambda w:mv(k.transpose(1,2),w),
        lambda t:(own,torch.nn.functional.pad(t,(0,x.size(1)-count))),
        lambda v:v[:,:count],settle),rate


def distribute(x,use,valid):
    # Entropic allocation. High release scores reduce the share.
    logx=x.masked_fill(~valid,1.).clamp_min(1e-30).log()
    return (logx-8*use).masked_fill(~valid,-torch.inf).softmax(1)


def lp(a,rows,cols,x,sign):
    """Unit RHS packing (+1) and covering (-1). x is a simplex direction.
    Along each ray the binding row determines the maximal/minimal feasible scale.
    """
    raw=mv(a,x)
    worst=(sign*raw).masked_fill(~rows,-torch.inf).amax(1,True)*sign
    scale=worst.clamp_min(1.e-14)
    m=(sign*(1-raw/scale)).masked_fill(~rows,0.)
    n=rows.sum(1,True)
    size=cols.sum(1,True)
    avg=a.sum(1)/n
    central=(avg*x).sum(1,True)
    # A symmetric equal-weight trial, followed by exact response on the same ray scale.
    drive=sign*(avg-central)/central.clamp_min(1e-12)
    step=distribute(x,.5+.125*drive,cols)-x
    z=-sign*mv(a,step)/scale
    def pull(w):
        t=mv(a.transpose(1,2),w)
        return -sign*(t-(x*t).sum(1,True))/scale
    def settle(use):
        return distribute(x,use,cols),torch.ones_like(scale)
    # Marginal opportunity versus cost; no owned row or exclusive controller.
    baseline=avg/central.clamp_min(1e-12)
    local=torch.stack([baseline.log1p(),(a.square().sum(1)/n).log1p(),
        sat(size*x,1.),torch.sigmoid(-drive),torch.sigmoid(drive).log1p()],2)
    valid=torch.zeros_like(cols)
    def request(v):
        # Route only to binding rows consuming the proposed release direction.
        cost=(sign*(raw[:,:,None]-a)).relu()*cols[:,None,:]
        t=mv(cost,v)/cost.sum(2).clamp_min(1e-14)
        return t*rows
    frame=Frame(cols,rows,sat(size*x,1.),local,m,torch.ones_like(m),
                (-m).relu(),-sign*scale.log().squeeze(1),step,z,pull,
                lambda t:(valid,torch.zeros_like(x)),request,settle)
    return frame,x/scale


def lp_path(net,inputs,ablation='full',steps=15):
    a,rows,cols,sign=inputs
    x=cols.to(a)/cols.sum(1,True)
    state=None
    values=[]
    for i in range(steps+1):
        obs,y=lp(a,rows,cols,x,sign)
        values.append(y)
        if i<steps:
            x,state,_=net(obs,state,ablation=ablation)
    return torch.stack(values,1)

"""One-step functional regulation of a frozen material proposal. No additional GGA."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def unit_routes(top, q, p, downstream):
    """All unit-source transfer weights, B x scenario x user x pipe."""
    n = p.size(-1)
    a,b = [i[:,None].expand_as(q) for i in top.edge_index.masked_fill(
        ~top.edge_mask[:,None],0).unbind(1)]
    up,down = torch.where(q>0,a,b),torch.where(q>0,b,a)
    send,recv = (up,down) if downstream else (down,up)
    valid = top.edge_mask[:,None] & (p.gather(2,up)>p.gather(2,down))
    mass = q.abs().masked_fill(~valid,0.)
    total = torch.zeros_like(p).scatter_add(2,send,mass)
    weight = mass/total.masked_fill(total==0,1.).gather(2,send)
    weight = weight*top.free[:,None].expand_as(p).gather(2,send)
    rank = p.argsort(2,descending=downstream).argsort(2)
    j = rank.gather(2,send)
    indexes = rank.gather(2,recv)*n+j
    L = p.new_zeros((*p.shape[:2],n*n)).scatter_add_(2,indexes,-weight).unflatten(-1,(n,n))
    eye = torch.eye(n,device=p.device,dtype=p.dtype).expand_as(L)
    response = torch.linalg.solve_triangular(L,eye,upper=False,unitriangular=True)
    edge = response.gather(2,j[...,None].expand(-1,-1,-1,n))
    ordered = edge.gather(3,rank[:,:,None].expand_as(edge))
    return (ordered*weight[...,None]).transpose(-1,-2)


def messages(routes,stim,capacity):
    """Compose edge -> user -> edge while keeping the two feedback directions separate."""
    network = (routes[0]+routes[1])*capacity[:,None,None,:]
    total = network.sum(-1,keepdim=True)
    weight = network/total.masked_fill(total==0,1.)
    mix,local = [],[]
    for path in routes:
        back = path*stim[...,None]
        back = back/(1+back.sum(2,keepdim=True))
        mix.append((back.transpose(-2,-1)@weight).mean(1))
        local.append(back.sum(2).mean(1))
    return torch.stack(mix,1),torch.stack(local,1)


def frozen_features(g,top,co,obs,*,store_routes=False):
    x,y,z = (obs[k] for k in ('x','y','z'))
    mask = top.edge_mask
    floor = torch.minimum(z,y)
    amount = (z-floor).sum(1,keepdim=True)
    live = amount>1.e-12
    safe = torch.where(live,amount,torch.ones_like(amount))
    orig = (z-floor)/safe
    ratio = x.masked_fill(~mask,1.)
    # Retain the existing score-span bound without changing the donation ledger.
    price = torch.maximum((floor/ratio).masked_fill(~mask,torch.inf).amin(1,keepdim=True),
                          (z/ratio).amax(1,keepdim=True)*math.exp(-6))
    eligible = (z>=y)&mask&live
    lo = ((price*x-floor)/safe).clamp_min(0.).minimum(orig)
    hi = ((torch.minimum(co.upper,math.exp(6)*price*x)-floor)/safe).clamp(0.,1.)
    lo = lo.masked_fill(~eligible,0.)
    hi = hi.maximum(orig).masked_fill(~eligible,0.)
    p,q,m = (obs[k] for k in ('pressure','flow','margin'))
    h = g.effective_res_heads().masked_fill(~top.fixed,-torch.inf).amax(1)
    l = g.effective_h_min().masked_fill(~top.free,torch.inf).amin(1)
    future = m+obs['dp']/(h-l).abs().clamp_min(1.e-6)[:,None,None]
    urgency = (.02-torch.minimum(m,future)).relu().masked_fill(~top.free[:,None],0.)
    stim = urgency/torch.hypot(urgency,urgency.new_tensor(.02))
    paths = [unit_routes(top,q,p,t) for t in (False,True)]
    mixing,point = messages(paths,stim,hi)
    release = (y-floor)/safe
    rel = amount/(amount+y).clamp_min(1.e-30)
    local = torch.stack((orig,release,hi,rel,(obs['action']-obs['a0'])/6.),2)
    features = torch.cat((obs['hidden'],obs['phys'],obs['slots'],local),2)
    result = dict(features=features.masked_fill(~mask[...,None],0.),mix=mixing,point=point,
                  gate=stim.amax((1,2))[:,None]*live,x=x,y=y,z=z,base=floor,
                  orig=orig,amount=amount,lo=lo,hi=hi)
    if store_routes:
        result.update(routes=torch.stack(paths,1),stim=stim)
    return result


class _Simplex(torch.autograd.Function):
    @staticmethod
    def forward(ctx,v,lo,hi):
        # Monotone water level. A generalized free-set derivative at an exact tie
        # lets previously zero receivers participate at identity initialization.
        left = (v-hi).amin(1,keepdim=True)
        right = (v-lo).amax(1,keepdim=True)
        for _ in range(55):
            mid = .5*(left+right)
            more = (v-mid).clamp(min=lo,max=hi).sum(1,keepdim=True)>1.
            left = torch.where(more,mid,left)
            right = torch.where(more,right,mid)
        raw = v-.5*(left+right)
        free = (raw>=lo-1.e-13)&(raw<=hi+1.e-13)&(hi>lo+1.e-13)
        ctx.save_for_backward(free)
        return raw.clamp(min=lo,max=hi)

    @staticmethod
    def backward(ctx,grad):
        free, = ctx.saved_tensors
        mean = (grad*free).sum(1,keepdim=True)/free.sum(1,keepdim=True).clamp_min(1)
        return free*(grad-mean),None,None


def distribute(inputs,change):
    p = inputs['orig']
    value = _Simplex.apply(p+change,inputs['lo'],inputs['hi'])
    same = (change==0).all(-1,keepdim=True)
    # Exact zero-residual forward even at ties, preserving the one-sided VJP.
    value = torch.where(same,value-value.detach()+p,value)
    return inputs['z']+inputs['amount']*(value-p)


class FunctionalBranch(nn.Module):
    def __init__(self,mode):
        super().__init__()
        if mode not in ('point','coord'):
            raise ValueError(mode)
        self.mode = mode
        self.support = nn.Sequential(nn.Linear(56,16),nn.SiLU())
        self.score = nn.Sequential(nn.Linear(48,16),nn.SiLU(),nn.Linear(16,1,bias=False))
        nn.init.zeros_(self.score[-1].weight)

    def preference(self,inputs):
        v = self.support(inputs['features'])
        if self.mode=='point':
            context = inputs['point'][...,None]*v[:,None]
        else:
            context = inputs['mix']@v[:,None]
        hidden = torch.cat((v,context.transpose(1,2).flatten(2)),2)
        return self.score(hidden).squeeze(-1).tanh()*inputs['gate']

    def forward(self,inputs):
        return distribute(inputs,self.preference(inputs))

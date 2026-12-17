"""One architecture for transport networks. No dataset identifiers or solver calls."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .box_softmax import box_softmax
from .genfp_execution import Consequences, Execution, exposure, bound
from .genfp_functional import DriveProposal
from .genfp_global_service import GlobalService
from .genfp_service_paths import ServicePaths, route
from .neural_physarum_v2 import _EdgeNodeLayer, _mlp
from .physical_observables import _relative_contrast


@dataclass(frozen=True)
class History:
    hidden: torch.Tensor
    margin: torch.Tensor
    predicted: torch.Tensor


# Preserve the validated X12 mass-target VJP (including imbalanced endpoint tails).
class EntropicSide(torch.autograd.Function):
    """One water level per sign and graph. VJP includes the moving mass target."""
    @staticmethod
    def forward(ctx,b,u,theta):
        total=b.sum(1,keepdim=True)
        t=theta[:,None]
        active=(total>0)&(t>0)&(t<1)
        # Solve for the smaller of selected and rejected mass to avoid loss of precision.
        complement=t>.5
        v=torch.where(complement,-u,u)
        frac=torch.where(active,torch.minimum(t,1.-t),.5)
        shift=frac.log()-torch.log1p(-frac)
        left=v.amin(1,keepdim=True)-shift
        right=v.amax(1,keepdim=True)-shift
        for _ in range(72):
            mid=.5*(left+right)
            high=(b*torch.sigmoid(v-mid)).sum(1,keepdim=True)>frac*total
            left=torch.where(high,mid,left)
            right=torch.where(high,right,mid)
        a=v-(left+right)*.5
        logit=torch.where(complement,-a,a)
        p=torch.where(active,torch.sigmoid(logit),t)
        ctx.save_for_backward(b,p,t,active,logit)
        return b*p

    @staticmethod
    def backward(ctx,grad):
        b,p,t,active,logit=ctx.saved_tensors
        # Normalized derivatives remain well defined even when endpoint tails round to 0/1.
        log_slope=-F.softplus(logit)-F.softplus(-logit)
        logmass=torch.where(b>0,b,1.).log().masked_fill(b<=0,-torch.inf)
        weights=torch.where(active,logmass+log_slope,0.).softmax(1)
        avg=torch.where(active,(grad*weights).sum(1,keepdim=True),0.)
        db=grad*p-(p-t)*avg
        du=torch.where(active,b*log_slope.exp()*(grad-avg),0.)
        dt=avg*b.sum(1,keepdim=True)
        return db,du,dt[:,0]


def settle(s, f, score, quota):
    def allocate(b):
        return EntropicSide.apply(b, score.masked_fill(b<=0,0.), quota)
    return s+allocate((f-s).relu())-allocate((s-f).relu())


def sat(z, scale=.02):
    return bound(z,scale)


def worst(m, mask):
    return m.masked_fill(~mask,torch.inf).amin(1).masked_fill(~mask.any(1),0.)


def focus(m, ms, mf, valid):
    margins = torch.stack([m, ms, mf],1).masked_fill(~valid[:,None],torch.inf)
    cutoff = margins.sort(2).values[:,:,min(1,m.size(1)-1)]
    low = margins.amin(1).masked_fill(~valid,0.)
    selected = valid & ((low<0)|(margins<=cutoff[:,:,None]+1.e-12).any(1))
    x = -low/.02
    z = torch.where(x < -32.,x,F.softplus(x.clamp_min(-32.),threshold=40.).log())
    z = z.masked_fill(~selected,-torch.inf)
    return torch.where(valid.any(1,True),z,0.).softmax(1)*valid, low


def standardize(b,score):
    # Explicit X9 per-side centering, including its original variance floor.
    total=b.sum(1,keepdim=True)
    norm=torch.where(total>0,total,1.)
    centered=(score-(b*score).sum(1,keepdim=True)/norm).masked_fill(b<=0,0.)
    tau=.1*((centered.square()*b).sum(1,keepdim=True)/norm+1.e-16).sqrt()
    return centered/tau


def logits(s,f,credit):
    d=f-s
    score=credit/torch.where(d!=0,d.abs(),1.)
    return standardize(d.relu(),score)+standardize((-d).relu(),score)


def route_channels(eq, values):
    """Return local node and edge embeddings, then upstream and downstream channels."""
    top, obj, p = eq.top, eq.service, eq.state.p
    q = eq.state.q.masked_fill(eq.passive,0.)
    a,b = [t[:,None].expand(-1,values.size(-1),-1) for t in top.edge_index.unbind(1)]
    z = values.transpose(1,2)
    if obj.edge:
        pos = (1+q.sign()[:,None])*.5
        def source(part):
            start = z.new_zeros((*z.shape[:2],p.size(1)))
            return start.scatter_add(2,a,z*part).scatter_add(2,b,z*(1-part))
        up,down = source(pos),source(1-pos)
        local = (up+down)/(1+up+down)
        direct = values
    else:
        up = down = local = z
        direct = (.5*(z.gather(2,a)+z.gather(2,b))).transpose(1,2)
    def send(src,forward):
        v = route(src,q[:,None].expand_as(a),p[:,None].expand_as(src),top.edge_index,
                  top.edge_mask,top.free,downstream=forward)
        return (v/(1+v[:,:1])).transpose(1,2)
    return local.transpose(1,2), direct, torch.cat([send(up,False),send(down,True)],-1)


class ConditionedReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Linear(32,1)
        self.delta = nn.Parameter(torch.zeros(33))
        self.gate = nn.Parameter(torch.zeros(33))

    def forward(self,h,beta):
        common = self.base(h)
        change = beta[:,None,None]*F.linear(h,self.delta[None,:32],self.delta[32:])
        g = F.linear(h,self.gate[None,:32],self.gate[32:]).sigmoid()
        return (3*common.tanh().squeeze(-1),3*(common+g*change).tanh().squeeze(-1))


class TransportEncoder(nn.Module):
    """The active nominal O layers. No legacy N-1 branch or second memory."""
    def __init__(self):
        super().__init__()
        self.edge_nom = _mlp(5,32,32)
        self.node_nom = _mlp(4,32,32)
        self.layers = nn.ModuleList(_EdgeNodeLayer(32) for _ in range(2))
        self.memory = nn.GRUCell(32,32)
        self.load_projection = nn.Linear(2,32,bias=False)
        self.head_projection = nn.Linear(1,32,bias=False)
        self.service_paths = ServicePaths('both',32)
        self.summary = GlobalService(32)
        self.readout = ConditionedReadout()

    def forward(self,eq,chart,x,history,margin):
        top, obj = eq.top,eq.service
        q,dp,p = eq.state.q,eq.transport.drop,eq.state.p
        em,nm = top.edge_mask,top.node_mask
        z = (p-(p*nm).sum(1,True)/nm.sum(1,True)).masked_fill(~nm,0.)
        z = z/z.abs().amax(1,True).clamp_min(1.e-12)
        net = (q[:,None]@top.full_incidence(q.dtype)).squeeze(1)
        term = net.masked_fill(~top.fixed,0.)
        total = net.relu().sum(1)
        governed = torch.minimum(term.relu().sum(1),(-term).relu().sum(1))
        beta = torch.where(total>1.e-15,(2*governed/total.clamp_min(1.e-15)-1).clamp(-1.,1.),0.)
        ref = (q.abs().sum(1,True)/em.sum(1,True)).clamp_min(1.e-12)
        node = torch.stack((z,net/torch.hypot(net,ref),_relative_contrast(net.abs(),nm),top.fixed.to(x)),2)
        density = (q*dp).abs()/x.masked_fill(~em,1.)
        edge = torch.stack((_relative_contrast(x,em),(x-chart.lower)/(chart.upper-chart.lower).clamp_min(1e-12),
                            _relative_contrast(q.abs(),em),_relative_contrast(dp.abs(),em),
                            _relative_contrast(density,em)),2)
        live, near = obj.on_edges(top,margin)
        load = torch.stack((live.to(x),sat(near,1.)),2)
        ez = self.edge_nom(edge)+self.load_projection(load)
        nz = self.node_nom(node)+self.head_projection((z*top.fixed)[...,None])
        gap = (.02-margin).relu().masked_fill(~obj.mask,0.)
        local,_,paths = route_channels(eq,sat(gap)[...,None])
        ez = ez.masked_fill(~em[...,None],0.)+F.linear(paths,self.service_paths.edge)
        nz = nz.masked_fill(~nm[...,None],0.)+F.linear(local,self.service_paths.node)
        for layer in self.layers:
            ez,nz = layer(ez,nz,top)
        u = ez+self.summary(margin,obj.mask)[:,None]
        h = torch.zeros_like(u) if history is None else history.hidden
        h = self.memory(u.flatten(0,1),h.flatten(0,1)).reshape_as(u).masked_fill(~em[...,None],0.)
        return h,beta


class GenFP(nn.Module):
    """One proposed exchange and one conditioned execution, shared across physics."""
    def __init__(self,local=True):
        super().__init__()
        self.body = TransportEncoder()
        self.drive = DriveProposal()
        self.coord = nn.Sequential(nn.Linear(50,16),nn.SiLU(),nn.Linear(16,1,bias=False))
        self.quota = nn.Sequential(nn.Linear(4,16),nn.Tanh(),nn.Linear(16,1))
        self.step = nn.Sequential(nn.Linear(12,16),nn.Tanh(),nn.Linear(16,1))
        self.execution = Execution(local)

    def forward(self,eq,chart,x,history=None):
        obj,r,top = eq.service,eq.response,eq.top
        valid = obj.mask
        m = obj.margin(eq.state)
        trend = torch.zeros_like(m) if history is None else m-history.margin
        error = torch.zeros_like(m) if history is None else m-history.predicted
        h,beta = self.body(eq,chart,x,history,m)
        inc = self.drive(eq.transport,x,top.edge_mask)
        logx = x.masked_fill(~top.edge_mask,1.).log()
        s,f = [box_softmax(logx+(a.masked_fill(~top.edge_mask,0.)+inc),chart)
               for a in self.body.readout(h,beta)]
        bs,bf = r.pulse(s-x),r.pulse(f-x)
        es,ef = [eq.estimate(d) for d in r.forward(bs,bf)]
        ms,mf = obj.margin(es),obj.margin(ef)
        w,low = focus(m,ms,mf,valid)
        credit = (bf-bs)*obj.pull(r,w,ef,es)
        u = logits(s,f,credit)
        rho = .5*(1-sat(low-.02))
        stim = torch.stack((rho,rho*sat(trend),rho*sat(error),rho*sat(mf-ms)),-1).masked_fill(~valid[...,None],0.)
        _,near,msg = route_channels(eq,stim)
        def rel(z):
            return z.abs()/z.abs().amax(1,True).clamp_min(1.e-14)
        denom = x.clamp_min(1.e-14)
        aux = torch.stack((sat((f-s)/denom),sat((s-x)/denom),sat((f-x)/denom),
                           rel(eq.state.q.masked_fill(eq.passive,0.)),rel(eq.transport.drop),sat(u,10.)),-1)
        change = 10*self.coord(torch.cat([h,near,msg,aux],2)).squeeze(2).tanh().masked_fill(~top.edge_mask,0.)
        context = torch.stack([beta,sat(worst(m,valid)),(w*sat(trend)).sum(1),(w*sat(error)).sum(1)],1)
        theta = (6*self.quota(context).squeeze(1)).sigmoid()
        z = ((worst(low,valid)-.02)/.02).clamp(0.,1.)
        p = settle(s,f,((1-z).square()*(1+2*z))[:,None]*u+change,theta)
        pulse = r.pulse(p-x)
        delta, = r.forward(pulse)
        cur = obj.margin(eq.state,True)
        nxt = obj.margin(eq.estimate(delta),True)
        risk = exposure(torch.minimum(cur,nxt),valid)
        def pooled(v,scale=.02):
            return (risk*sat(v,scale)).sum(1)
        lo,hi = worst(cur,valid),worst(nxt,valid)
        stress = ((-cur/.02).sigmoid()*valid).sum(1)/valid.sum(1).clamp_min(1)
        ratio = obj.on_objects(top,(p-x)/denom)
        step_in = torch.stack([beta,0*beta,0*beta,sat(lo),sat(lo,.2),sat(hi),sat(hi,.2),stress,
                               pooled(nxt-cur),pooled(trend),pooled(error),pooled(ratio,.1)],1)
        raw = self.step(step_in).squeeze(1)
        alpha = raw.sigmoid()
        predicted = eq.estimate(type(delta)(alpha[:,None]*delta.q,alpha[:,None]*delta.p))
        prior = obj.margin(predicted,True)
        effect = alpha[:,None]*pulse*obj.pull(r,exposure(prior,valid),predicted,eq.state)
        feedback = Consequences(cur,prior,valid,alpha*eq.slope(pulse,delta),effect)
        y = self.execution(x,p,raw,feedback)
        dy, = r.forward(r.pulse(y-x))
        forecast = eq.estimate(dy)
        out = dict(theta=theta,alpha=alpha,s=s,f=f,proposal=p,credit=credit,
                   change=change,step_inputs=step_in,forecast=forecast,effect=effect)
        return y,History(h,m,obj.margin(forecast)),out

"""P2-X2: two fixed proposals, state-conditioned dose and capacity-constrained selection."""
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
PREV=ROOT.parent/"bioai_micro_exchange_20261215_O8Htop"
sys.path.insert(0,str(PREV))
from p2_x_core import (Flow,sign_secant,tv,base,old,nominal,propose,load,sha,read,save,
                       GATE,SEEDS,MATCH,ready,solve,count,validate,frozen,POWER,equal_move,state)
from p2_x_run import solved,compress,SPLITS

ARMS=("rq","ha","ra","aq","soft")
DELTA=.02
PLAN=ROOT/"GENFP_MICRO_X2_2026-12-15.md"
SOURCE="fde3eda76010330b560bc95cacd432a03eb868c96cce8fb8c0daf2ad3b80bb14"


def dose(current,shared,full):
    a=(DELTA-torch.minimum(current,full))/DELTA
    rho=torch.sigmoid(a)
    return (torch.sigmoid(-a)+rho*torch.sigmoid((full-shared)/DELTA)).clamp(0.,1.),rho


def targets(flow,q0,qs,qf):
    margins=torch.stack([(q.abs()-flow.min)/flow.scale for q in (q0,qs,qf)],dim=1)
    masked=margins.masked_fill(~flow.cap[:,None],torch.inf)
    low=masked.amin(2)
    theta,rho=dose(*low.unbind(1))
    # Include the entire second-place tie. Sorting cannot silently name a preferred pipe.
    cutoff=masked.sort(2).values[:,:,min(1,masked.size(2)-1)]
    u=margins.amin(1)
    selected=flow.cap&((u<0)|(masked<=cutoff[:,:,None]+1.e-12).any(1))
    x=-u/DELTA
    logw=torch.where(x < -32.,x,F.softplus(x.clamp_min(-32.),threshold=40.).log())
    weight=logw.masked_fill(~selected,-torch.inf).softmax(1)
    assert selected.any(1).all() and torch.isfinite(weight).all()
    return theta,weight,dict(rho=rho,m0=low[:,0],ms=low[:,1],mf=low[:,2],
                              members=selected,neff=weight.square().sum(1).reciprocal())


def hard_side(b,score,theta):
    amount=b.sum(1,keepdim=True)*theta[:,None]
    ordered,index=score.sort(1,descending=True)
    cum=b.gather(1,index).cumsum(1)
    cut=ordered.gather(1,(cum<amount).sum(1,keepdim=True).clamp_max(b.size(1)-1))
    eps=1.e-12*(1.+cut.abs())
    strict=b*(score>cut+eps)
    tied=b*((score-cut).abs()<=eps)
    avail=tied.sum(1,keepdim=True)
    portion=(amount-strict.sum(1,keepdim=True))/torch.where(avail>0,avail,1.)
    y=strict+tied*portion.clamp(0.,1.)
    return torch.where(theta[:,None]>=1,b,torch.where(theta[:,None]<=0,0.,y))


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


def soft_side(b,score,theta):
    total=b.sum(1,keepdim=True)
    norm=torch.where(total>0,total,1.)
    mean=(b*score).sum(1,keepdim=True)/norm
    centered=(score-mean).masked_fill(b<=0,0.)
    tau=.1*((centered.square()*b).sum(1,keepdim=True)/norm+1.e-16).sqrt()
    return EntropicSide.apply(b,centered/tau,theta)


def allocate(s,f,credit,theta,soft=False):
    assert s.shape==f.shape==credit.shape and theta.shape==(s.size(0),)
    assert ((theta>=0)&(theta<=1)).all() and torch.isfinite(credit).all()
    assert all((v>=0).all() and (v.sum(1)-1).abs().max()<1.e-12 for v in (s,f))
    d=f-s
    score=credit/torch.where(d!=0,d.abs(),1.)
    fn=soft_side if soft else hard_side
    pos=fn(d.relu(),score,theta)
    neg=fn((-d).relu(),score,theta)
    y=s+pos-neg
    y=torch.where(theta[:,None]==0,s,torch.where(theta[:,None]==1,f,y))
    # At exactly zero exchange, no ranking or arbitrary score should enter the answer.
    return torch.where(tv(s,f)[:,None]==0,s,y)


def check_mass(y,s,f,theta):
    total=tv(s,f)
    assert torch.isfinite(y).all() and (y.sum(1)-1.).abs().max()<3.e-12
    assert (y>=torch.minimum(s,f)-1.e-13).all() and (y<=torch.maximum(s,f)+1.e-13).all()
    err=torch.maximum((tv(y,s)-theta*total).abs(),(tv(y,f)-(1-theta)*total).abs())
    u=2*theta*(1-theta)*total
    dist=tv(y,s+(f-s)*theta[:,None])
    assert err.max()<3.e-12 and (dist<=u+3.e-12).all()
    return dict(B=total,theta=theta,dist=dist,room=u,err=err)


def signals(flow,q0,qs,qf,pulse,conduct,multi,exact=False):
    theta,weight,diag=targets(flow,q0,qs,qf)
    if multi:
        l=weight*sign_secant(qf,qs)/flow.scale
    else:
        selected,l=flow.weights(qf,qs)
        weight=selected.to(qf)/selected.sum(1,keepdim=True)
    c=pulse*flow.transpose(conduct,l,exact)
    true=(weight*(qf.abs()-qs.abs())/flow.scale).sum(1)
    residual=(true-c.sum(1)).abs()
    assert residual.max()<1.e-8
    diag.update(credit=c,residual=residual,weight=weight)
    return theta,c,diag


def local(flow,g,co,x,sol,s,f,arm):
    assert arm in ARMS
    G=sol["G"]
    base_g=nominal(g,co,x)
    factor=G*sol["dP"]/base_g.masked_fill(~flow.edge,1.)
    us,uf=((nominal(g,co,v)-base_g)*factor for v in (s,f))
    q0=sol["Q"]
    qs,qf=(q0+flow.response(G,pulse) for pulse in (us,uf))
    if arm=="ha":
        # HA reads both predictions for dose, but uses no target-specific transpose pass.
        theta,_,diag=targets(flow,q0,qs,qf)
        y=s+theta[:,None]*(f-s)
    else:
        theta,c,diag=signals(flow,q0,qs,qf,uf-us,G,arm!="ra")
        if arm=="rq":
            theta=torch.full_like(theta,.5)
        y=allocate(s,f,c,theta,arm=="soft")
    diag.update(check_mass(y,s,f,theta))
    return y,diag

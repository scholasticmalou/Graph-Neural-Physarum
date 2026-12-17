"""X17: one budget price, two proposals and an independent execution fraction."""
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
X15=Path(os.environ["GENFP_X15"])
sys.path.insert(0,str(X15))
import p2_x15_eval as prior
from p2_x15_model import (torch, old, backbone, ops, save, sha, read, write, state, stack,
                          grad, batches, prev, control, np)
from p2_x12_model import logits, messages, stimuli, sat
from p2_factors import forecast

nn=torch.nn
SPEC=ROOT/"GENFP_MICRO_ONE_PRICE_2026-12-15.md"
assert sha(SPEC)=="80eaecc1419873a4df074253573c757118275421e256cb6f79394dc37883d4ea"
PARENT=sha(prior.OUT/"complete.json")
assert PARENT=="a49bec44e26479cd64eccffb203f566e9acc32cf687605a500e52c9cedce8044"
assert prior.contract()==read(prior.OUT/"complete.json")["lock"]


class Price(torch.autograd.Function):
    @staticmethod
    def forward(ctx,s,f,ell):
        d=f-s
        sign=d.sign()
        b=d.abs()
        pos,neg=d.relu().sum(1,True),(-d).relu().sum(1,True)
        live=(pos>0)&(neg>0)
        # Solve for one price, not one threshold per side. Use the rejected
        # mass near full acceptance to avoid subtracting two saturated sums.
        span=ell.masked_fill(b==0,0.).abs().amax(1,True)+80.
        lo,hi=-span,span
        for _ in range(76):
            mid=(lo+hi)*.5
            q=ell-sign*mid
            above=(q>=0).to(d)
            tail=(-q.abs()).sigmoid()
            residual=(d*above).sum(1,True)+(d*(1-2*above)*tail).sum(1,True)
            high=residual>0
            lo,hi=torch.where(high,mid,lo),torch.where(high,hi,mid)
        price=torch.where(live,(lo+hi)*.5,0.)
        q=ell-sign*price
        p=q.sigmoid().masked_fill((b==0)|~live,0.)
        slope=(-q.abs()).sigmoid()*q.abs().sigmoid()
        logw=b.masked_fill(b==0,1.).log()-nn.functional.softplus(q)-nn.functional.softplus(-q)
        logw=logw.masked_fill(b==0,-torch.inf)
        weights=torch.where(live,logw,0.).softmax(1)*live
        ctx.save_for_backward(d,p,slope,weights)
        ctx.mark_non_differentiable(price)
        return s+d*p,price

    @staticmethod
    def backward(ctx,v,_):
        d,p,slope,weights=ctx.saved_tensors
        centered=v-(weights*v).sum(1,True)
        df=p*centered
        return v-df,df,d*slope*centered


def proposals(g,flow,co,sol,x,h,s,f,previous,history):
    q=sol["Q"]
    qs,qf,pulse,_=forecast(flow,g,co,x,sol,s,f,True)
    _,w,_=ops.targets(flow,q,qs,qf)
    features=ops.objects(flow,q,qs,qf,previous)
    err=torch.zeros_like(q) if history is None else (
        (q.abs()-history.abs())/flow.scale).masked_fill(~flow.cap,0.)
    coeff=w*ops.sign_secant(qf,qs)/flow.scale
    credit=pulse*flow.transpose(sol["G"],coeff,False)
    return dict(source=s,full=f,weight=w,features=features,error=err,q_s=qs,q_f=qf,
                credit=credit,hidden=h,B=ops.tv(s,f))


def design(g,flow,top,sol,x,pm,a):
    features,err,w=a["features"],a["error"],a["weight"]
    s,f=a["source"],a["full"]
    u=logits(s,f,a["credit"])
    q=sol["Q"].masked_fill(pm,0.)
    stim=stimuli(features,err,flow.cap)
    msg=messages(stim,q,sol["P"],top,True)
    denom=x.clamp_min(1.e-14)
    def rel(y):
        return y.abs()/y.abs().amax(1,True).clamp_min(1.e-14)
    aux=torch.stack((sat((f-s)/denom),sat((s-x)/denom),sat((f-x)/denom),
                     rel(q),rel(sol["dP"]),sat(u,10.)),-1)
    context=torch.stack([ops.boundary(g,sol),
        sat(features[...,0].masked_fill(~flow.cap,torch.inf).amin(1)),
        (w*sat(features[...,1])).sum(1),(w*sat(err)).sum(1)],1)
    feat=torch.cat((a["hidden"],stim,msg,aux,context[:,None].expand(-1,x.shape[1],-1)),2)
    return u,feat


class Single(nn.Module):
    def __init__(self,seed):
        super().__init__()
        key=f"ratio10{seed}"
        path=prior.OUT/(key+".json")
        assert read(prior.OUT/"complete.json")["jobs"][key]==sha(path)
        inherited=prior.load("ratio10",seed)
        assert state(inherited.state_dict())==read(path)["full"]
        # Use the old file only as a source of tensors. Never register the dose network.
        self.base=inherited.direction.base.requires_grad_(False)
        coord=inherited.direction.coord
        first=coord[0]
        wider=nn.Linear(54,16,dtype=torch.double)
        with torch.no_grad():
            wider.weight.zero_()
            wider.weight[:,:50].copy_(first.weight)
            wider.bias.copy_(first.bias)
        coord[0]=wider
        self.head=nn.ModuleDict(dict(coord=coord,step=inherited.head)).requires_grad_(True)
        assert sum(p.numel() for p in self.parameters())==27828
        assert sum(p.numel() for p in self.parameters() if p.requires_grad)==1121
        assert not any("dose" in k for k in self.state_dict())
        self.eval()

    def forward(self,g,mask,record=False,last_bias=None):
        co,flow,top=g.coordinates(),ops.Flow(g),ops.topology(g)
        x=backbone.start(g)
        weights=tuple(p[None].expand(g.batch_size,*p.shape) for p in self.head.parameters())
        W,b,V=weights[:3]
        pm=old.passive_mask(g)
        h=previous=history=None
        actions,frames,power,margin=[],[],[],[]
        with old.certified_path_inputs(self.base,pm),old.guard() as fixes,ops.count() as ledger:
            for t in range(16):
                sol=ops.solved(g,co,mask,x)
                p=sol["dissipation"]*ops.POWER
                m=(sol["Q"].abs()-flow.min+1.e-6)/flow.scale
                power.append(p)
                margin.append(m.masked_fill(~flow.cap,torch.inf).amin(1))
                if record:
                    frames.append(dict(x=x,power=p,**{k:sol[k] for k in ("Q","P","G","cap_deficit")}))
                if t==15:
                    break
                s,f,h=ops.propose(self.base,g,top,co,x,sol,h)
                a=proposals(g,flow,co,sol,x,h,s,f,previous,history)
                previous=a["features"][...,0]
                u,feat=design(g,flow,top,sol,x,pm,a)
                z=nn.functional.silu(torch.bmm(feat,W.transpose(1,2))+b[:,None])
                change=10*torch.bmm(z,V.transpose(1,2)).squeeze(2).tanh().masked_fill(~flow.edge,0.)
                ell=u+change
                if last_bias is not None and t==14:
                    ell=ell+last_bias
                proposal,price=Price.apply(s,f,ell)
                co.require_feasible(proposal)
                # Post-settlement logging only. Neither control reads this ratio.
                with torch.no_grad():
                    B=a["B"]
                    theta=ops.tv(proposal,s)/B.masked_fill(B==0,1.)
                    bill=ops.check_mass(proposal,s,f,theta.clamp(0,1))
                    assert (proposal.sum(1)-1).abs().max()<3.e-12
                preview=old.parent.realized_preview(flow,g,co,x,proposal,sol)
                inputs,peak,pred=old.features(g,flow,sol,x,proposal,preview,a,m)
                inputs=control(inputs,"ratio10")
                alpha=old.readout(weights[3:],inputs,"state")
                y=x+alpha[:,None]*(proposal-x)
                co.require_feasible(y)
                planned,move=ops.tv(proposal,x),ops.tv(y,x)
                assert (move-alpha*planned).abs().max()<2.e-12
                if t<14:
                    history=old.parent.realized_preview(flow,g,co,x,y,sol)
                step=dict(alpha=alpha,theta=theta,price=price[:,0],planned=planned,move=move,
                          logits=ell,mass=bill["err"],pred=pred)
                if record:
                    step.update(a,proposal=proposal,features_head=feat,inputs=inputs,change=change,
                                preview=preview,rank=u,peak=peak)
                actions.append(step)
                x=y
        ops.check_ledger(ledger,g.batch_size)
        P=torch.stack(power)
        M=torch.stack(margin)
        logratio=(P[1:]/P[:1]).log()
        loss=old.parent.shaped(M[1:],logratio)
        assert torch.isfinite(loss).all()
        return dict(loss=loss,ell=logratio,margin=M,ok=M>=0,frames=frames,actions=actions,views=weights,
                    info=dict(ledger=dict(ledger),fixes=fixes))

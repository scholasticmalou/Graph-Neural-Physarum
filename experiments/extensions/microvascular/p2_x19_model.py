"""X19: train only the common offset; retain the X15 side-wise score differences."""
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
X17=Path(os.environ["GENFP_X17"])
sys.path.insert(0,str(X17))
import p2_x17_eval as price
from p2_x17_model import (X15,prior,prev,old,ops,backbone,torch,np,nn,Price,design,forecast,
                          grad,batches,state,sha,read,save,write,stack,control)

SPEC=ROOT/"GENFP_MICRO_SHARED_SHIFT_2026-12-15.md"
assert sha(SPEC)=="9accd403f50df8498261fb5cf1faa65fd3e692fc1603fe3cbfd7ad9018160319"
PARENT=sha(price.OUT/"complete.json")
assert PARENT=="9a0e5c5df8e7fb556b33fc6bd9dc18c755ea4c9d2b00b6dc3176a755d13f82cf"
assert price.contract()==read(price.OUT/"complete.json")["lock"]
ARMS=("bare","anchor")
JOBS=tuple((arm,i) for arm in ARMS for i in (0,1))


class Level(torch.autograd.Function):
    """Implicit derivatives of the side water level, including moving capacities."""
    @staticmethod
    def forward(ctx,b,q,t):
        mass=b.sum(1)
        live=mass>0
        assert ((t>0)&(t<1)).all()
        u=q.masked_fill(b==0,0.)
        lo=u.amin(1)-80
        hi=u.amax(1)+80
        for _ in range(76):
            mid=(lo+hi)*.5
            high=(b*(u-mid[:,None]).sigmoid()).sum(1)>t*mass
            lo,hi=torch.where(high,mid,lo),torch.where(high,hi,mid)
        level=torch.where(live,(hi+lo)*.5,0.)
        z=u-level[:,None]
        w=b*z.sigmoid()*(-z).sigmoid()
        total=w.sum(1)
        assert (total[live]>0).all()
        ctx.save_for_backward(w,(z.sigmoid()-t[:,None]).masked_fill(b==0,0.),
                              mass,total.masked_fill(~live,1.))
        return level

    @staticmethod
    def backward(ctx,v):
        w,res,mass,total=ctx.saved_tensors
        scale=v/total
        return res*scale[:,None],w*scale[:,None],-mass*scale


def midpoint(s,f,q,theta):
    d=f-s
    cap=torch.cat((d.relu(),(-d).relu()))
    levels=Level.apply(cap,q.repeat(2,1),theta.repeat(2))
    pos,neg=levels.chunk(2)
    return (pos+neg)*.5


def make_head(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1215900+seed)
        head=nn.Sequential(nn.Linear(4,16),nn.Tanh(),nn.Linear(16,1)).double()
        nn.init.zeros_(head[-1].weight)
        nn.init.zeros_(head[-1].bias)
    return head


class Shift(nn.Module):
    def __init__(self,arm,seed,source):
        super().__init__()
        assert arm in ARMS
        self.arm=arm
        layers=dict(base=source.direction.base,coord=source.direction.coord,step=source.head)
        if arm=="anchor":
            layers["dose"]=source.direction.dose
        self.fixed=nn.ModuleDict(layers).requires_grad_(False)
        self.head=make_head(seed)
        self.eval()
        self.audit_modules()

    def audit_modules(self):
        assert sum(p.numel() for p in self.fixed.parameters())==27764+468*(self.arm=="anchor")
        assert sum(p.numel() for p in self.head.parameters())==97
        assert not any(p.requires_grad for p in self.fixed.parameters())
        assert any("dose" in k for k in self.state_dict())==(self.arm=="anchor")

    def ingredients(self,g,flow,top,co,x,sol,h,s,f,previous,history,pm):
        qs,qf,pulse,gain=forecast(flow,g,co,x,sol,s,f,True)
        q=sol["Q"]
        _,w,_=ops.targets(flow,q,qs,qf)
        features=ops.objects(flow,q,qs,qf,previous)
        error=torch.zeros_like(q) if history is None else (
              (q.abs()-history.abs())/flow.scale).masked_fill(~flow.cap,0.)
        coeff=w*ops.sign_secant(qf,qs)/flow.scale
        credit=pulse*flow.transpose(sol["G"],coeff,False)
        a=dict(source=s,full=f,weight=w,features=features,error=error,q_s=qs,q_f=qf,
               credit=credit,hidden=h,B=ops.tv(s,f))
        u,feat=design(g,flow,top,sol,x,pm,a)
        change=10*self.fixed["coord"](feat[...,:50]).squeeze(2).tanh().masked_fill(~flow.edge,0.)
        raw=u+change
        context=feat[:,0,50:]
        if self.arm=="anchor":
            r,z=old.parent.projections(features,w,error,h)
            t,_=self.fixed["dose"].readout(features,w,gain,a["B"],r,z,"err")
            mu=midpoint(s,f,raw,t)
            a["origin_theta"]=t
        else:
            mu=x.new_zeros(x.size(0))
        a.update(raw=raw,rank=u,context=context,change=change,mu=mu)
        return a

    def forward(self,g,mask,record=False,bias=None):
        co,flow,top=g.coordinates(),ops.Flow(g),ops.topology(g)
        x=backbone.start(g)
        views=tuple(p[None].expand(g.batch_size,*p.shape) for p in self.head.parameters())
        w,b,v,c=views
        h=history=previous=None
        pm=old.passive_mask(g)
        frames,actions,power,margin=[],[],[],[]
        with old.certified_path_inputs(self.fixed["base"],pm),old.guard() as fixes,ops.count() as ledger:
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
                s,f,h=ops.propose(self.fixed["base"],g,top,co,x,sol,h)
                a=self.ingredients(g,flow,top,co,x,sol,h,s,f,previous,history,pm)
                previous=a["features"][...,0]
                z=torch.tanh(torch.bmm(w,a["context"][:,:,None]).squeeze(2)+b)
                shift=6*((v[:,0]*z).sum(1)+c[:,0])
                if bias is not None:
                    shift=shift+bias
                ell=a["raw"]+(shift-a["mu"])[:,None]
                proposal,nu=Price.apply(s,f,ell)
                co.require_feasible(proposal)
                with torch.no_grad():
                    B=a["B"]
                    theta=ops.tv(proposal,s)/B.masked_fill(B==0,1.)
                    bill=ops.check_mass(proposal,s,f,theta.clamp(0.,1.))
                    assert (proposal.sum(1)-1.).abs().max()<3.e-12
                preview=old.parent.realized_preview(flow,g,co,x,proposal,sol)
                inputs,peak,pred=old.features(g,flow,sol,x,proposal,preview,a,m)
                inputs=control(inputs,"ratio10")
                alpha=self.fixed["step"](inputs).squeeze(1).sigmoid()
                y=x+alpha[:,None]*(proposal-x)
                co.require_feasible(y)
                planned,move=ops.tv(proposal,x),ops.tv(y,x)
                assert (move-alpha*planned).abs().max()<2.e-12
                if t<14:
                    history=old.parent.realized_preview(flow,g,co,x,y,sol)
                action=dict(shift=shift,alpha=alpha,theta=theta,price=nu[:,0],planned=planned,
                            move=move,mass=bill["err"],pred=pred,logits=ell)
                if record:
                    action.update(a,inputs=inputs,proposal=proposal,preview=preview,peak=peak)
                actions.append(action)
                x=y
        ops.check_ledger(ledger,g.batch_size)
        P,M=torch.stack(power),torch.stack(margin)
        ell=(P[1:]/P[:1]).log()
        loss=old.parent.shaped(M[1:],ell)
        assert torch.isfinite(loss).all()
        return dict(loss=loss,ell=ell,margin=M,ok=M>=0,frames=frames,actions=actions,views=views,
                    info=dict(ledger=dict(ledger),fixes=fixes))


def build(arm,seed):
    net=prior.load("ratio10",seed)
    f=prior.OUT/(f"ratio10{seed}.json")
    assert sha(f)==read(prior.OUT/"complete.json")["jobs"][f.stem]
    assert state(net.state_dict())==read(f)["full"]
    return Shift(arm,seed,net)

"""X15: execute a learned amount of the frozen L-Path exchange."""
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
X14=Path(os.environ["GENFP_X14"])
sys.path.insert(0,str(X14))
import p2_x14_model as old
from p2_x14_model import torch, np, ops, state, stack, grad, sha, read, save, write, batches, prev
from p2_x12_data import old as backbone
from p2_x14_fit import stamp as parent_stamp

SPEC=ROOT/"GENFP_MICRO_RADIUS_2026-12-15.md"
assert sha(SPEC)=="aecf7237d8470b303d0ade704ef31e9cf2c5d6b9b3c36501b23a2b0d29d73e0f"
PARENT=sha(X14/"fit/sealed.json")
assert PARENT=="7b4783e20acc88102bd656574d74cffc04bf9a206f5416c7344e9d8d6bab6636"
assert parent_stamp()==read(X14/"fit/sealed.json")["lock"]
ARMS=("ratio10","fixed","radius")
SCALE=.01


def fraction(m,b):
    u=m/b
    small=u<1.e-4
    safe=u.masked_fill(small,1.)
    v=u.masked_fill(~small,0.).square()
    return torch.where(small,1+v*(-1/3+v*2/15),safe.tanh()/safe)


def control(inputs,arm):
    if arm=="fixed":
        return torch.zeros_like(inputs)
    x=inputs.clone()
    x[...,1:3]=0.
    return x


def execute(z,m,arm):
    if arm=="ratio10":
        return z.sigmoid(),torch.zeros_like(z)
    b=SCALE*z.exp()
    return fraction(m,b),b


class Policy(old.Policy):
    def __init__(self,arm,seed):
        assert arm in ARMS
        super().__init__("state",seed)
        self.arm=arm

    def forward(self,g,mask,record=False,force=None,last_delta=None):
        net=self.direction
        co,flow,top=g.coordinates(),ops.Flow(g),ops.topology(g)
        x=backbone.start(g)
        w,b,v,c=self.views(g.batch_size)
        passive=old.passive_mask(g)
        history=last=hidden=None
        actions,frames,power,margin=[],[],[],[]
        with old.certified_path_inputs(net.base,passive),old.guard() as fixes,ops.count() as ledger:
            for t in range(16):
                sol=ops.solved(g,co,mask,x)
                p=sol["dissipation"]*ops.POWER
                m=(sol["Q"].abs()-flow.min+1.e-6)/flow.scale
                margin.append(m.masked_fill(~flow.cap,torch.inf).amin(1))
                power.append(p)
                if record:
                    frames.append(dict(x=x,power=p,**{k:sol[k] for k in ("Q","P","G","cap_deficit")}))
                if t==15:
                    break
                s,f,hidden=ops.propose(net.base,g,top,co,x,sol,hidden)
                original,last,a=old.parent.decide(net.dose,"err","sq",g,flow,co,x,hidden,sol,s,f,last,history,True)
                u,change,message=net.adjustment(top,flow,sol,x,a,passive)
                proposal=old.settle(s,f,u+change,a["theta"])
                mass=ops.check_mass(proposal,s,f,a["theta"])["err"]
                preview=old.parent.realized_preview(flow,g,co,x,proposal,sol)
                features,peak,pred=old.features(g,flow,sol,x,proposal,preview,a,m)
                inputs=control(features,self.arm)
                h=torch.tanh(torch.bmm(w,inputs.unsqueeze(2)).squeeze(2)+b)
                z=(v[:,0]*h).sum(1)+c[:,0]
                if last_delta is not None and t==14:
                    z=z+last_delta
                planned=ops.tv(proposal,x)
                alpha,radius=execute(z,planned,self.arm)
                if force is not None:
                    alpha=torch.full_like(alpha,force)
                y=proposal if force==1 else x+alpha[:,None]*(proposal-x)
                co.require_feasible(y)
                move=ops.tv(y,x)
                assert (move-alpha*planned).abs().max()<2.e-12
                assert (y.sum(1)-1.).abs().max()<3.e-12
                if self.arm!="ratio10" and force is None:
                    assert (radius>0).all() and radius.isfinite().all() and (move<=radius+2.e-12).all()
                if t<14:
                    history=old.parent.realized_preview(flow,g,co,x,y,sol)
                step=dict(alpha=alpha,z=z,radius=radius,planned=planned,move=move,inputs=inputs,
                          mass=mass,peak=peak,pred=pred,theta=a["theta"])
                if record:
                    step.update(a,original=original,proposal=proposal,preview=preview,
                                change=change,message=message)
                actions.append(step)
                x=y
        ops.check_ledger(ledger,g.batch_size)
        p=torch.stack(power)
        margin=torch.stack(margin)
        ell=(p[1:]/p[:1]).log()
        loss=old.parent.shaped(margin[1:],ell)
        assert torch.isfinite(loss).all()
        return dict(loss=loss,ell=ell,margin=margin,ok=margin>=0,frames=frames,actions=actions,
                    views=(w,b,v,c),info=dict(ledger=dict(ledger),fixes=fixes))

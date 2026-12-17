"""X20. Same trainable tensor as X19 bare, now a logit of the common quota."""
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
X19=Path(os.environ["GENFP_X19"])
sys.path.insert(0,str(X19))
from p2_x19_model import (torch,np,nn,Shift,old,ops,prev,prior,read,save,sha,write,state,
                          stack,control,grad,batches,backbone,Price,midpoint)
from p2_x19_bare import load_bare

SPEC=ROOT/"GENFP_MICRO_DIRECT_ADOPTION_2026-12-15.md"
assert sha(SPEC)=="a10394f7e59b21b5bb2e640d7034468563381893436b0977917120412eb88479"
PARENT=sha(X19/"release/complete.json")
assert PARENT=="379ac0ee4b0c7679a4366af36af4783e348a80ce96b7fb4320e3e850ca56e0a0"
SEAL=X19/"fit/sealed.json"
assert sha(SEAL)==read(X19/"release/complete.json")["lock"]["seal"]


def origin(seed):
    key=f"bare{seed}"
    folder=X19/"fit"/key
    assert sha(folder/"done.json")==read(SEAL)["jobs"][key]
    meta=read(folder/"done.json")
    assert sha(folder/"e24.pt")==meta["model"] and sha(folder/"history.json")==meta["history"]
    return folder,meta


class Direct(Shift):
    def __init__(self,seed):
        folder,meta=origin(seed)
        # Only the frozen modules are transferred. Shift builds the original random head.
        fixed=load_bare(folder/"e24.pt",seed).fixed
        src=nn.ModuleDict(dict(direction=nn.ModuleDict(dict(base=fixed["base"],coord=fixed["coord"])),
                               head=fixed["step"]))
        super().__init__("bare",seed,src)
        assert state(self.fixed.state_dict())==meta["frozen"]
        assert state(self.head.state_dict())==meta["init"]!=meta["head"]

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
                eta=6*((v[:,0]*z).sum(1)+c[:,0])
                if bias is not None:
                    eta=eta+bias
                theta=eta.sigmoid()
                proposal=old.settle(s,f,a["raw"],theta)
                co.require_feasible(proposal)
                bill=ops.check_mass(proposal,s,f,theta)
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
                action=dict(eta=eta,alpha=alpha,theta=theta,planned=planned,move=move,
                            mass=bill["err"],pred=pred)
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

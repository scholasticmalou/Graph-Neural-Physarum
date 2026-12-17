"""Execution control on the archived X12 L-Path directions."""
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
X12=Path(os.environ["GENFP_X12"])
sys.path.insert(0,str(X12))
from p2_x12_data import ops, old, batches, torch, np, sha, read, save, write, state
from p2_x12_model import sat, settle, parent, passive_mask, certified_path_inputs, guard
import p2_x12_eval as prev

SPEC=ROOT/"GENFP_MICRO_EXECUTION_2026-12-15.md"
assert sha(SPEC)=="1a507313308b61aa731c36f42212c61a93b93c316cfeae349b88815623f989a8"
assert sha(prev.DEST/"complete.json")=="3e20bf02e735176cd2018b3f9d681be4ceb13a6eaefc07aaf7f373cffb7f588b"
SEAL=read(prev.DEST/"complete.json")
assert SEAL["lock"]==prev.lock()
ARMS=("constant","state")
NN=torch.nn


def features(g,flow,sol,x,proposal,preview,a,margin):
    relative=(proposal-x)/x.clamp_min(1.e-14)
    peak=relative.abs().masked_fill(~flow.edge,0.).amax(1)
    predicted=(preview.abs()-flow.min+1.e-6)/flow.scale
    risk=-torch.minimum(margin,predicted)/.02
    weights=risk.masked_fill(~flow.cap,-torch.inf).softmax(1)
    def pooled(z,scale=.02):
        return (weights*sat(z,scale)).sum(1)
    def worst(z):
        return z.masked_fill(~flow.cap,torch.inf).amin(1)
    m,p=worst(margin),worst(predicted)
    stress=(((-margin/.02).sigmoid()*flow.cap).sum(1)/flow.cap.sum(1))
    signal=torch.stack([ops.boundary(g,sol),sat(ops.tv(proposal,x),.01),sat(peak,.1),
                        sat(m),sat(m,.2),sat(p),sat(p,.2),stress,pooled(predicted-margin),
                        pooled(a["features"][...,1]),pooled(a["error"]),pooled(relative,.1)],1)
    return signal,peak,p


def readout(weights,z,arm):
    # Each example shares its parameter view across all 15 steps. The batch axis
    # makes the per-trajectory parameter gradients available in a single VJP.
    w,b,v,c=weights
    inputs=z if arm=="state" else torch.zeros_like(z)
    hidden=torch.tanh(torch.bmm(w,inputs.unsqueeze(2)).squeeze(2)+b)
    return ((v[:,0]*hidden).sum(1)+c[:,0]).sigmoid()


def stack(result,k,where="actions"):
    return torch.stack([a[k] for a in result[where]])


class Policy(NN.Module):
    def __init__(self,arm,seed):
        super().__init__()
        assert arm in ARMS
        self.arm=arm
        self.direction=prev.load("l_path",seed)
        receipt=prev.DEST/f"l_path{seed}.json"
        assert sha(receipt)==SEAL["jobs"][receipt.stem]
        assert state(self.direction.state_dict())==read(receipt)["state"]
        assert not any(p.requires_grad for p in self.direction.parameters())
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1215400+seed)
            self.head=NN.Sequential(NN.Linear(12,16),NN.Tanh(),NN.Linear(16,1)).double()
        NN.init.zeros_(self.head[-1].bias)
        NN.init.zeros_(self.head[-1].weight)
        assert sum(p.numel() for p in self.head.parameters())==225
        self.eval()

    def views(self,n):
        return tuple(p.unsqueeze(0).expand(n,*p.shape) for p in self.head.parameters())

    def forward(self,g,mask,record=False,force=None,last_delta=None):
        net=self.direction
        co,flow,top=g.coordinates(),ops.Flow(g),ops.topology(g)
        x=old.start(g)
        weights=self.views(g.batch_size)
        passive=passive_mask(g)
        history=last=hidden=None
        frames,actions,power,margin=[],[],[],[]
        with certified_path_inputs(net.base,passive),guard() as fixes,ops.count() as ledger:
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
                s,f,hidden=ops.propose(net.base,g,top,co,x,sol,hidden)
                original,last,a=parent.decide(net.dose,"err","sq",g,flow,co,x,hidden,sol,s,f,last,history,True)
                u,c,message=net.adjustment(top,flow,sol,x,a,passive)
                proposal=settle(s,f,u+c,a["theta"])
                bill=ops.check_mass(proposal,s,f,a["theta"])
                preview=parent.realized_preview(flow,g,co,x,proposal,sol)
                inputs,peak,pred=features(g,flow,sol,x,proposal,preview,a,m)
                alpha=readout(weights,inputs,self.arm)
                if force is not None:
                    alpha=torch.full_like(alpha,force)
                if t==14 and last_delta is not None:
                    alpha=alpha+last_delta
                y=proposal if force==1 else x+alpha[:,None]*(proposal-x)
                co.require_feasible(y)
                planned=ops.tv(proposal,x)
                move=ops.tv(y,x)
                assert (move-alpha*planned).abs().max()<2.e-12
                assert (y.sum(1)-1.).abs().max()<3.e-12
                if t<14:
                    history=parent.realized_preview(flow,g,co,x,y,sol)
                info=dict(alpha=alpha,planned=planned,move=move,peak=peak,pred=pred,inputs=inputs,
                          mass=bill["err"],theta=a["theta"])
                if record:
                    info.update(a,original=original,proposal=proposal,preview=preview,
                                message=message,change=c)
                actions.append(info)
                x=y
        ops.check_ledger(ledger,g.batch_size)
        P=torch.stack(power)
        M=torch.stack(margin)
        ell=(P[1:]/P[:1]).log()
        loss=parent.shaped(M[1:],ell)
        assert torch.isfinite(loss).all()
        return dict(loss=loss,ell=ell,margin=M,ok=M>=0,frames=frames,actions=actions,views=weights,
                    info=dict(ledger=dict(ledger),fixes=fixes))


def grad(net,r,verify=False):
    loss=r["loss"]
    if verify:
        slow=torch.autograd.grad(loss,tuple(net.head.parameters()),torch.eye(len(loss),dtype=loss.dtype,
            device=loss.device),is_grads_batched=True,retain_graph=True)
    batch=torch.autograd.grad(loss.sum(),r["views"])
    norms=torch.cat([z.flatten(1) for z in batch],1).norm(dim=1)
    assert torch.isfinite(norms).all()
    for j,(p,z) in enumerate(zip(net.head.parameters(),batch,strict=True)):
        if verify:
            torch.testing.assert_close(z,slow[j],atol=1.e-8,rtol=2.e-7)
        p.grad=(z/norms.clamp_min(1.).view(-1,*([1]*p.ndim))).mean(0)
    return dict(raw=float(norms.max()),clips=int((norms>1).sum()),
                net_norm=float(torch.cat([p.grad.flatten() for p in net.head.parameters()]).norm()))

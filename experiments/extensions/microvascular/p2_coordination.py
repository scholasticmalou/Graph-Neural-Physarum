"""P2-X9b: learned acceptance from realized calibration and risk-weighted GRU state."""
from pathlib import Path
from contextlib import contextmanager
import os
import sys
import json
import torch
from torch import nn
from torch.nn import functional as F

BASE=Path(os.environ["GENFP_X7"])
ROOT=Path(os.environ["GENFP_X9"])
sys.path.append(str(BASE/"experiments/extensions/microvascular"))
from p2_factors import (ops, Frozen, forecast, head, state, reference,
                        read, sha, plan, X3, loss, count, check_ledger)
from p2_passive import passive_mask, certified_path_inputs
from p2_trace_blocks import guard, lock
from p2_factors_admit import census


OUT=ROOT/"coordination"
X5=BASE/"archive/micro_passive_20261215"
SCORE=ROOT/"GENFP_MICRO_FEEDBACK_2026-12-15_GATE.json"
SPEC=ROOT/"GENFP_MICRO_COORDINATION_2026-12-15.md"
DELTA=.02
TOL=1.e-6
T=15
MODES=("old","loss","err","gru")
JOBS=("h0","h1","sq0","sq1")


def save(path,data):
    temp=path.with_name(path.name+".partial")
    with temp.open("w",encoding="utf8") as fp:
        json.dump(data,fp,allow_nan=False,indent=1,default=lambda x:x.item())
    temp.replace(path)


def contract():
    assert sha(SPEC)=="ba281c28c32043950744b5213f98e47cdf3c6aa61ae2b10a44e8a64efcce2211"
    assert sha(SCORE)=="6ebb19b4e71ad056557c79804009e0caf6c79f81aa9590cc24d1ac3c550961d6"
    decision=read(SCORE)
    assert decision["allowed"] and all(decision["checks"].values())
    assert decision["past"]==sha(ROOT/"past.json")
    assert decision["code"]==sha(ROOT/"p2_feedback_score.py")
    return dict(scope=sha(SPEC),admission=sha(SCORE),backbone=lock(),torch=str(torch.__version__),
                code=sha(Path(__file__)),admit_code=sha(BASE/"experiments/extensions/microvascular/p2_factors_admit.py"))


def shaped(margin,ell):
    scaled=(margin-DELTA)/DELTA
    debit=DELTA*F.softplus(-scaled)
    allow=torch.sigmoid(scaled)
    later=(1.-allow)
    discount=1.-(later.flip(0).cumsum(0).flip(0)-later)/len(margin)
    return (debit+1.-allow*discount*torch.sigmoid(-ell)).mean(0)


def projections(items,weight,err,h):
    sat=lambda z:z/torch.hypot(z,z.new_tensor(DELTA))
    sides=items[...,2:4]
    effect=torch.cat((sat(err)[...,None],sat(sides+err[...,None])-sat(sides)),-1)
    return ((effect*weight[...,None]).sum(1),(h*weight[...,None]).sum(1))


class Coordination(nn.Module):
    def __init__(self,seed):
        super().__init__()
        init=head(seed)
        self.register_buffer("scales",init.scales)
        self.object=init.object
        self.mix=init.merge[:2]
        self.output=nn.Linear(51,1,dtype=torch.float64)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        assert sum(p.numel() for p in self.parameters())==468

    def readout(self,items,w,gain,amount,err_summary,h_summary,mode):
        v=self.object(items/torch.hypot(items,self.scales))
        aux=torch.stack((gain,amount),-1)
        feat=torch.cat(((v*w[...,None]).sum(1),aux/torch.hypot(aux,aux.new_tensor([.05,.01]))),-1)
        v=self.mix(feat)
        if mode not in ("err","gru"):
            err_summary=torch.zeros_like(err_summary)
        if mode!="gru":
            h_summary=torch.zeros_like(h_summary)
        design=torch.cat((v,err_summary,h_summary),1)
        return self.output(design).squeeze(1).sigmoid(),design


def new_state(job):
    seed=int(job[-1])
    net=Coordination(seed)
    m=Frozen(seed)
    assert state(m.state_dict())==reference(job[:-1],seed)["backbone"]
    return m,net


def realized_preview(flow,g,co,x,y,sol):
    # Evaluate only the action that was actually chosen. No new physical solve.
    previous=ops.nominal(g,co,x).masked_fill(~flow.edge,1.)
    current=ops.nominal(g,co,y)
    pulse=(current-previous)*(sol["G"]*sol["dP"]/previous)
    return sol["Q"]+flow.response(sol["G"],pulse)


def decide(net,mode,arm,g,flow,co,x,h,sol,s,f,previous,prior,record):
    q=sol["Q"]
    qs,qf,pulse,gain=forecast(flow,g,co,x,sol,s,f,True)
    _,w,_=ops.targets(flow,q,qs,qf)
    items=ops.objects(flow,q,qs,qf,previous)
    e=(torch.zeros_like(q) if prior is None else ((q.abs()-prior.abs())/flow.scale).masked_fill(~flow.cap,0.))
    u,r=projections(items,w,e,h)
    theta,design=net.readout(items,w,gain,ops.tv(s,f),u,r,mode)
    if arm=="sq":
        coeff=w*ops.sign_secant(qf,qs)/flow.scale
        credit=pulse*flow.transpose(sol["G"],coeff,False)
        assert (credit.sum(1)-(coeff*(qf-qs)).sum(1)).abs().max()<1.e-8
        y=ops.allocate(s,f,credit,theta,soft=True)
    else:
        assert arm=="h"
        y=(1.-theta[:,None])*s+theta[:,None]*f
        y=torch.where((ops.tv(s,f)==0)[:,None],s,y)
    bill=ops.check_mass(y,s,f,theta)
    data=dict(theta=theta,design=design,mass_error=bill["err"])
    if record:
        data.update(error=e,features=items,summary=u,risk=r,weight=w,source=s,full=f,
                    q_s=qs,q_f=qf,gain=gain,B=bill["B"],hidden=h)
        if arm=="sq":
            data["credit"]=credit
    return y,items[...,0],data


def rollout(m,net,mode,arm,g,occ,record=False):
    assert mode in MODES
    flow,co,top=ops.Flow(g),g.coordinates(),ops.topology(g)
    x=ops.old.start(g)
    h=previous=prior=None
    power=[];margin=[];service=[];acts=[];frames=[]
    with certified_path_inputs(m,passive_mask(g)),guard() as fixes,count() as ledger:
        for t in range(16):
            sol=ops.solved(g,co,occ,x)
            p=sol["dissipation"]*ops.POWER
            power.append(p)
            service.append(sol["cap_feasible"])
            if record:
                frames.append(dict(x=x,power=p,**{k:sol[k] for k in ("P","Q","G","cap_deficit")}))
            if t>0:
                slack=(TOL-(flow.min-sol["Q"].abs()))/flow.scale
                margin.append(slack.masked_fill(~flow.cap,torch.inf).amin(1))
            if t==T:
                break
            s,f,h=ops.propose(m,g,top,co,x,sol,h)
            y,previous,data=decide(net,mode,arm,g,flow,co,x,h,sol,s,f,previous,prior,record)
            if t<T-1 and (mode in ("err","gru") or record):
                prior=realized_preview(flow,g,co,x,y,sol)
            acts.append(data)
            x=y
    check_ledger(ledger,g.batch_size)
    p=torch.stack(power)
    e=(p[1:]/p[:1]).log()
    margin=torch.stack(margin)
    ok=torch.stack(service)
    rho=(-margin).relu().log1p()
    assert torch.equal(margin>=0,ok[1:])
    obj=loss(e,rho,"old") if mode=="old" else shaped(margin,e)
    assert torch.isfinite(obj).all()
    info=dict(ledger=dict(ledger),fixes=fixes)
    return dict(loss=obj,m=margin,ell=e,ok=ok,rho=rho,actions=acts,frames=frames,info=info)


@contextmanager
def linear_trace(net):
    # Gradients at each affine output include all future steps, not just the current readout.
    layers=[net.object[0],net.mix[0],net.output]
    layers_io={layer:[] for layer in layers}
    def log(module,args,out):
        layers_io[module].append((args[0].detach(),out))
    handles=[layer.register_forward_hook(log) for layer in layers]
    try:
        yield layers_io
    finally:
        for h in handles:
            h.remove()


def backward(net,run,trace):
    """One full BPTT. Recover each example's exact contribution before summing."""
    params=list(net.parameters())
    line=[z for block in trace.values() for _,z in block]
    assert len(line)==3*T
    controls=[x["theta"] for x in run["actions"]]
    targets=[run["m"],run["ell"],*controls,*params,*line]
    grads=torch.autograd.grad(run["loss"].sum(),targets)
    assert all(torch.isfinite(v).all() for v in grads)
    batch=len(run["loss"])
    terms=[]
    cursor=2+T+len(params)
    for layer,io in trace.items():
        assert len(io)==T
        ins=torch.stack([a.reshape(batch,-1,a.size(-1)) for a,_ in io],dim=1).flatten(1,2)
        outs=torch.stack([b.reshape(batch,-1,b.size(-1)) for b in grads[cursor:cursor+T]],dim=1).flatten(1,2)
        cursor+=T
        terms.extend([outs.transpose(1,2).bmm(ins),outs.sum(1)])
    for v,tot in zip(terms,grads[2+T:2+T+len(params)],strict=True):
        torch.testing.assert_close(v.sum(0),tot,rtol=1.e-8,atol=1.e-8)
    per=torch.cat([v.flatten(1) for v in terms],1)
    assert per.shape==(batch,468)
    mag=per.norm(dim=1)
    adjusted=per/mag.clamp_min(1.)[:,None]
    grad=adjusted.mean(0)
    assert grad.norm()<=1.+1.e-10
    for p,g in zip(params,grad.split([x.numel() for x in params]),strict=True):
        p.grad=g.reshape_as(p)
    return dict(per=per,cap=adjusted,norm=mag,action=torch.stack(grads[2:2+T]),
                margin=grads[0],power=grads[1])

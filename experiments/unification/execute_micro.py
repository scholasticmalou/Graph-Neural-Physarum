"""U2 Microvascular adapter: reuse X27's proposal and both U1 boundary fields."""
from collections import Counter
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
U1=Path(os.environ["GENFP_U1"])
sys.path.insert(0,str(U1))
from drive_eval import trained, inputs, path_rows
from micro_drive import (core, ops, torch, PH, checked, sha, read, save, state, mixed, ref_pair,
                         batch_plan, train_data, retreat)
from p2_x12_data import batches
from genfp_execution import Execution, Consequences, exposure

PARENT="7db1e72360c81e9b6a922016da003f1840caca6a2eb4e908e856dacd8d6287a5"
ARMS=("global","local")
SPEC=HERE/"GENFP_U2_EXECUTION_2026-12-16.md"
FIT=HERE/"fit"


def pin():
    assert __debug__ and sha(U1/"fit/sealed.json")==PARENT
    proof=read(U1/"fit/sealed.json")["lock"]["parent"]
    assert all(sha(U1/k)==h for k,h in proof["code"].items())
    return dict(parent=PARENT,spec=sha(SPEC),code={k:sha(HERE/k) for k in
                ("genfp_execution.py","execute_micro.py","execute_gate.py","execute_fit.py")})


def init(arm,seed,device="cpu"):
    assert arm in ARMS and seed in (0,1)
    actor,adapt=trained("split",seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1613000+seed)
        layer=Execution(arm=="local").double()
    return actor.to(device),adapt.to(device),layer.to(device)


def stream(seed):
    _,gm,_,_=train_data()
    for (info,g,mask),step in zip(batches(seed),batch_plan(seed),strict=True):
        ids=torch.tensor(info["ids"])
        assert step["step"]==info["step"] and len(ids)==4
        if mask is not None:
            mask=torch.cat([mask,torch.zeros_like(mask[:4])])
        yield dict(step=info["step"],ids=info["ids"],event=info["event"],lr=step["lr"]),ops.combine(g,gm.slice(ids)),mask


def consequence(flow,resp,sol,x,p,raw,pulse,delta):
    alpha=raw.sigmoid()
    q=sol["Q"]
    expected=q+alpha[:,None]*delta
    current,pred=[((v.abs()-flow.min+1e-6)/flow.scale).masked_fill(~flow.cap,0.) for v in (q,expected)]
    weight=exposure(pred,flow.cap)
    coeff=weight*ops.sign_secant(expected,q)/flow.scale
    effect=(alpha[:,None]*pulse)*resp.transpose(coeff)
    slope=alpha*((2*delta-pulse)*sol["dP"]).sum(1)/sol["dissipation"]
    return Consequences(current,pred,flow.cap,slope,effect)


def rollout(actor,adapt,layer,g,mask,record=False):
    co,flow,top=g.coordinates(),ops.Flow(g),ops.topology(g)
    old=core.old
    x=core.backbone.start(g)
    pm=old.passive_mask(g)
    h=prev=last=None
    frames,actions,ep,rm=[],[],[],[]
    book=Counter()
    more=0
    with retreat("B04"),checked() as corrected,old.certified_path_inputs(actor.fixed["base"],pm),old.guard() as fixes,ops.count() as ledger:
        for t in range(16):
            sol=ops.solved(g,co,mask,x)
            q=sol["Q"]
            power=sol["dissipation"]*ops.POWER
            m=(q.abs()-flow.min+1.e-6)/flow.scale
            rm.append(m.masked_fill(~flow.cap,torch.inf).amin(1))
            ep.append(power)
            if record:
                frames.append(dict(x=x,power=power,**{k:sol[k] for k in ("Q","P","G","cap_deficit")}))
            if t==15:
                break
            resp=core.Response(g,mask,flow,co,x,sol,book)
            pair,n=ref_pair(resp,g,sol)
            more+=n
            inc=adapt(pair,x,g.edge_mask)
            base=actor.fixed["base"]
            act,h=base.decide(g,top,co,x,sol,h)
            shared=(3*base.core.readout.base(h).squeeze(-1).tanh()).masked_fill(~g.edge_mask,0.)
            s,f=ops.project(x,shared+inc,co),ops.project(x,act+inc,co)
            a=core.attribution(flow,resp,sol,x,s,f,prev,last,h,g,top,pm,actor)
            prev=a["features"][...,0]
            theta=(6*actor.head(a["context"]).squeeze(-1)).sigmoid()
            p=old.settle(s,f,a["raw"],theta)
            co.require_feasible(p)
            ops.check_mass(p,s,f,theta)
            pulse=resp.pulse(p-x)
            dq,=resp.forward(pulse)
            z=core.control(old.features(g,flow,sol,x,p,q+dq,a,m)[0],"ratio10")
            raw=actor.fixed["step"](z).squeeze(1)
            obs=consequence(flow,resp,sol,x,p,raw,pulse,dq)
            y=layer(x,p,raw,obs)
            co.require_feasible(y)
            dy,=resp.forward(resp.pulse(y-x))
            last=q+dy
            if record:
                realised=((last.abs()-flow.min+1e-6)/flow.scale).masked_fill(~flow.cap,torch.inf).amin(1)
                forecast=obs.preview.masked_fill(~flow.cap,torch.inf).amin(1)
                check=(exposure(obs.preview,flow.cap)*(obs.preview-obs.current)).sum(1)
                actions.append(dict(y=y,proposal=p,alpha=raw.sigmoid(),theta=theta,credit=obs.effect,
                                    planned=ops.tv(p,x),move=ops.tv(y,x),mean_before=check,
                                    prior_margin=forecast,margin_hat=realised,forecast=last,err=a["error"],
                                    slope=obs.slope,step_inputs=z,before_move=ops.tv(p,x)*raw.sigmoid()))
            x=y
    ops.check_ledger(ledger,len(x))
    assert book["factor"]==15*len(x) and book["transpose"]==30*len(x) and book["forward"]==60*len(x)
    power,margin=torch.stack(ep),torch.stack(rm)
    ell=(power[1:]/power[:1]).log()
    loss=old.parent.shaped(margin[1:],ell)
    assert loss.isfinite().all()
    return dict(frames=frames,actions=actions,power=power,margin=margin,ok=margin>=0,ell=ell,loss=loss,
                info=dict(ledger=dict(ledger),response=dict(book),extra_rhs=more,fixes=fixes,corrections=corrected))

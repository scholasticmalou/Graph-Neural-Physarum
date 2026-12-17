"""Gate, fit and seal P2 sequentially. Every comparison is from the same MicroO seeds."""
import sys
import time
import math
from pathlib import Path

import torch
from p2_policy import (BASE, ROOT, SEEDS, SEAL, ARMS, COND, OCC, PHASE, STAGES, SCALE,
    Policy, boundary, old, data, state, sha, save, read, events, batch_plan, material_batch,
    control, topology, costs, solve, meter, signatures)


def flat(g):
    return torch.cat([t.flatten() for t in g])


def gradients(value,m):
    return torch.autograd.grad(value,m.readout(),retain_graph=True)


def gate(device):
    tr,cache=data(),events()
    batch=batch_plan(0,"joint")[0][0]
    g,occ=material_batch(tr,cache,"joint",0,batch,device)
    assert occ is None
    plain=Policy("joint",0).to(device)
    conditional=Policy("contrast",0).to(device)
    assert not conditional.core.readout.delta.any()
    with meter() as calls:
        e,p,ok,h=costs(conditional,g)
        with torch.no_grad():
            a,b,_,history=costs(plain,g)
            for u,v in zip(h,history,strict=True):
                torch.testing.assert_close(u.x,v.x,rtol=0,atol=0)
            assert torch.equal(e,a) and torch.equal(p,b)
            for v in h:
                z=boundary(g,v.sol)
                torch.testing.assert_close(z[:4],torch.ones_like(z[:4]),rtol=1.e-9,atol=1.e-9)
                assert torch.equal(z[4:],-torch.ones_like(z[4:]))
                g.coordinates().require_feasible(v.x)
        d,n=(flat(gradients(t.mean(),conditional)[:2]) for t in e.chunk(2))
        raw=gradients(e.mean(),conditional)
        common,contrast=flat(raw[:2]),raw[2]
        torch.testing.assert_close(common,(d+n)/2,rtol=1.e-8,atol=1.e-9)
        torch.testing.assert_close(contrast,(d-n)/2,rtol=1.e-8,atol=1.e-9)
        assert contrast.norm()>0
        ramp=conditional.core.readout.delta
        direction=torch.cos(torch.arange(33,dtype=torch.double)).to(device)
        def loss(delta):
            ramp.copy_(delta*direction)
            return costs(conditional,g)[0].mean()
        with torch.no_grad():
            hfd=1e-6
            fd=(loss(hfd)-loss(-hfd))/(2*hfd)
            ramp.zero_()
        torch.testing.assert_close(fd,(contrast@direction),rtol=1e-5,atol=1e-6)
        # Real non-bridge impairment in training only.
        idx=cache["count"].nonzero().flatten()[:4]
        idx=idx[idx%2==1]
        if not len(idx):
            idx=(cache["count"]*(torch.arange(64)%2)).nonzero().flatten()[:2]
        damage,mask=material_batch(tr,cache,"damage_cond",0,idx,device)
        assert mask is not None and mask.any(1).all()
        ee,pp,_,hh=costs(conditional,damage,mask)
        assert (pp>0).any()
        combined=(ee+SCALE*pp).mean()
        combined.backward()
        assert all(v.grad is None or torch.isfinite(v.grad).all() for v in conditional.parameters())
        assert ramp.grad is not None and ramp.grad.norm()>0
        torch.testing.assert_close(*hh[0].sol["Q"].chunk(2),atol=1e-8,rtol=1e-9)
        # Node pressure reference choice and edge ordering are distinct invariance checks.
        with torch.no_grad():
            ramp.copy_(direction*.03)
            half=tr.slice(batch).to(device)
            co=half.coordinates()
            x=old.start(half)
            z0=solve(half,co,x)
            for anchor in range(4):
                alt=control(half,z0,[anchor])
                assert (boundary(alt,z0)==-1).all()
            sol=hh[0].sol
            chart=damage.coordinates()
            y=hh[0].x
            act,_=conditional.decide(damage,topology(damage),chart,y,sol,None)
            rev=old.replace(damage,edge_index=damage.edge_index.flip(1))
            revobs=solve(rev,chart,y,mask)
            r,_=conditional.decide(rev,topology(rev),chart,y,revobs,None)
            torch.testing.assert_close(act,r,rtol=1e-8,atol=1e-8)
            order=torch.arange(y.shape[1]-1,-1,-1,device=device)
            cols=("edge_mask","lengths","d_init","hematocrit","capillary_mask","q_min_capillary")
            perm=old.replace(damage,edge_index=damage.edge_index[:,:,order],
                    **{k:getattr(damage,k)[:,order] for k in cols})
            py=y[:,order]
            pc=perm.coordinates()
            po=solve(perm,pc,py,mask[:,order])
            check,_=conditional.decide(perm,topology(perm),pc,py,po,None)
            torch.testing.assert_close(check,act[:,order],rtol=1e-8,atol=1e-8)
            assert not act[~damage.edge_mask].any()
            ramp.zero_()
    result=dict(device=device,signature=signatures(),cache=sha(ROOT/"events.json"),
        starts=[Policy("joint",s).initial for s in SEEDS],fd=float(fd),vjp=float(contrast@direction),
        common=float(common.norm()),contrast=float(contrast.norm()),damage=float(combined.detach()),solves=calls)
    save(ROOT/f"gate_{device}.json",result)
    print("GATE",device,result["fd"],result["vjp"],result["damage"],calls,flush=True)


def checked():
    checks=[read(ROOT/f"gate_{device}.json") for device in ("cpu","cuda")]
    for k in ("signature","cache","starts"):
        assert checks[0][k]==checks[1][k]
    for k in ("common","contrast","damage","vjp"):
        assert math.isclose(checks[0][k],checks[1][k],rel_tol=1.e-7,abs_tol=1.e-7)
    assert checks[0]["signature"]==signatures() and checks[0]["cache"]==sha(ROOT/"events.json")
    return {f.name:sha(f) for f in (ROOT/"gate_cpu.json",ROOT/"gate_cuda.json",ROOT/"events.json")}


def sealed(stage):
    src=ROOT/f"seal_{stage}.json"
    rec=read(src)
    assert rec["gate"]==checked()
    for label,row in rec["runs"].items():
        assert sha(ROOT/label/"e24.pt")==row["weights"]
        assert sha(ROOT/label/"history.json")==row["history"]
    return rec


def gradient_log(e,p,m):
    # No optimization here. The same rollout supplies all four VJPs.
    result={}
    for field,values in (("eff",e),("gap",p)):
        left,right=[gradients(z.mean(),m) for z in values.chunk(2)]
        d,n=flat(left[:2]),flat(right[:2])
        even=(d+n)/2
        odd=(d-n)/2
        scale=float((d.square().sum()/2+n.square().sum()/2).sqrt())
        product=float(d.norm()*n.norm())
        record=dict(d=float(d.norm()),n=float(n.norm()),mean=float(even.norm()),diff=float(odd.norm()),
                    cos=float(d@n)/product if product>0 else None,
                    retain=float(even.norm())/scale if scale else None)
        if m.conditional:
            actual=(left[2]+right[2])/2
            torch.testing.assert_close(actual,odd,rtol=1e-7,atol=2e-8)
            record["branch"]=float(actual.norm())
        result[field]=record
    return result


def fit(arm,s):
    assert arm in ARMS and s in SEEDS
    stage=PHASE[arm]
    gates=checked()
    if stage!="A":
        sealed("A" if stage=="B" else "B")
    folder=ROOT/(arm+str(s))
    folder.mkdir(exist_ok=True)
    if (folder/"done.json").exists():
        assert sha(folder/"e24.pt")==read(folder/"done.json")["weights"]
        return
    tr,cache=data(),events()
    plan=batch_plan(s,arm)
    m=Policy(arm,s).train()
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=1.e-4)
    initial=state(m.state_dict())
    progress=folder/"progress.pt"
    history=[]
    if progress.exists():
        z=torch.load(progress,weights_only=True)
        assert z["gate"]==gates and z["initial"]==initial
        m.load_state_dict(z["state"])
        opt.load_state_dict(z["optimizer"])
        history=z["history"]
    for k in range(len(history),192):
        tic=time.monotonic()
        ids,lr=plan[k]
        g,occ=material_batch(tr,cache,arm,k,ids)
        opt.param_groups[0]["lr"]=lr
        opt.zero_grad(set_to_none=True)
        with meter() as ledger:
            e,p,ok,h=costs(m,g,occ,anchors=arm=="anchor")
            diag=gradient_log(e,p,m) if stage!="A" and k//8 in (0,1,11,23) else None
            loss=(e+SCALE*p).mean()
            loss.backward()
        assert ledger["calls"]==16 and ledger["systems"]==128
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        if stage!="A":
            torch.testing.assert_close(*h[0].sol["Q"].chunk(2),atol=1e-8,rtol=1e-8)
        opt.step()
        history.append(dict(step=k,ids=ids.tolist(),lr=lr,
            damaged=int(occ.any(1).sum()) if occ is not None else 0,
            event=[] if occ is None else occ[:4].nonzero().tolist(),
            loss=float(loss.detach()),eff=float(e.detach().mean()),gap=float(p.detach().mean()),
            ok=int(ok.sum()),grad=float(norm),diag=diag,solves=ledger,seconds=time.monotonic()-tic))
        if (k+1)%8==0:
            ep=(k+1)//8
            temp=folder/"next.tmp"
            torch.save(m.state_dict(),temp)
            temp.replace(folder/f"e{ep}.pt")
            torch.save(dict(gate=gates,initial=initial,history=history,state=m.state_dict(),
                       optimizer=opt.state_dict()),temp)
            temp.replace(progress)
            save(folder/"history.json",history)
            print(arm,s,ep,sum(v["ok"] for v in history[-8:]),round(sum(v["seconds"] for v in history),1),
                  round(sum(v["loss"] for v in history[-8:])/8,6),flush=True)
    assert state(m.state_dict())!=initial and gates==checked()
    save(folder/"done.json",dict(arm=arm,seed=s,gate=gates,scale=SCALE,initial=initial,
        shared_start=m.initial,state=state(m.state_dict()),weights=sha(folder/"e24.pt"),
        history=sha(folder/"history.json"),solves=sum(v["solves"]["systems"] for v in history),
        seconds=sum(v["seconds"] for v in history),damaged=sum(v["damaged"] for v in history),
        delta_norm=float(m.core.readout.delta.detach().norm()) if m.conditional else None))


def seal(stage):
    result={}
    stamp=checked()
    tr,cache=data(),events()
    for s in SEEDS:
        for arm in STAGES[stage]:
            label=arm+str(s)
            folder=ROOT/label
            rec=read(folder/"done.json")
            assert rec["arm"]==arm and rec["seed"]==s
            assert rec["gate"]==stamp and rec["solves"]==24576 and rec["scale"]==SCALE
            assert rec["shared_start"]==SEAL[str(s)]["initial"]
            assert rec["weights"]==sha(folder/"e24.pt") and rec["history"]==sha(folder/"history.json")
            m=Policy(arm,s)
            assert rec["initial"]==state(m.state_dict())
            m.load_state_dict(torch.load(folder/"e24.pt",weights_only=True))
            assert state(m.state_dict())==rec["state"]
            order=batch_plan(s,arm)
            history=read(folder/"history.json")
            assert len(history)==len(order)==192
            for i,(row,(idx,rate)) in enumerate(zip(history,order,strict=True)):
                assert row["step"]==i and row["ids"]==idx.tolist() and row["lr"]==rate
                assert math.isfinite(row["loss"]) and row["solves"]["systems"]==128
                if stage=="C":
                    _,mask=material_batch(tr,cache,arm,i,idx)
                    assert ([] if mask is None else mask[:4].nonzero().tolist())==row["event"]
            if arm in COND:
                assert rec["delta_norm"]>0
                ref=read(ROOT/(("joint" if arm=="contrast" else "damage")+str(s))/"history.json")
                for v in ("eff","gap","loss","ids","event"):
                    assert ref[0][v]==history[0][v]
            if arm in OCC:
                assert rec["damaged"]==12*int((cache["count"]>0).sum())
            result[label]=rec
    save(ROOT/f"seal_{stage}.json",dict(gate=stamp,runs=result))
    print("SEALED",stage,sha(ROOT/f"seal_{stage}.json"),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1]=="gate":
        gate(sys.argv[2])
    elif sys.argv[1]=="fit":
        fit(sys.argv[2],int(sys.argv[3]))
    elif sys.argv[1]=="seal":
        seal(sys.argv[2])
    else:
        raise ValueError(sys.argv)

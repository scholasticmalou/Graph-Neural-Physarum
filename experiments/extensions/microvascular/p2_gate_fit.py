"""A single edge gate on the existing MicroO condition readout; no changes to the simulator."""
from pathlib import Path
from dataclasses import replace
from time import perf_counter
import sys
import math

import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
PREV=ROOT.parent/"bioai_p2_train_20261214_E1nz0M"
sys.path.insert(0,str(PREV))
import p2_policy as base
from p2_policy import (old,BASE,SEEDS,state,read,save,sha,topology,solve,meter,pressure,
                       costs,events,batch_plan,material_batch,SCALE,project,TOL,flow_boundary)
from p2_fit import sealed,flat

PLAN=ROOT/"GENFP_MICRO_GATE_2026-12-15.md"
MATCH={"gated":"contrast","damage_gated":"damage_cond"}
FROZEN={
    "seal_B.json":"9793cba3d2bc27937551de9ed0a0a8aca233ac3432bbb87d7f448bead491fa1d",
    "seal_C.json":"3301347b78d625c775a2ae964c5ab2bc2c5289b7c129bd28d9d5e44dd22f7db2",
    "events.pt":"85bab624cfc36203db4cce5f02aeb227a01681c74c02f88c2cee2092d824c029",
    "synthetic.json":"d1c31c25fdd571ccb2c89940fd1a606572399ff9f1fcb2b9c42a3882060405e6",
    "p2_policy.py":"9b99ddffdeb7ca15c1784fd704b3e83ee13d2b692c845d28bd590b666abbc57d",
    "p2_fit.py":"d43794d5570c026aaebca0eea187e2a09a6365c6d580e4150d97e3a3130ea531"}


class GatedReadout(base.ContrastReadout):
    def __init__(self,previous):
        super().__init__(previous.base)
        self.delta=previous.delta
        self.gate=nn.Parameter(torch.zeros_like(self.delta))
        self.capture=None

    def forward(self,h):
        w=self.base(h)
        raw=self.beta[:,None,None]*F.linear(h,self.delta[None,:32],self.delta[32:])
        openness=torch.sigmoid(F.linear(h,self.gate[None,:32],self.gate[32:]))
        if self.capture is not None:
            self.capture(w,raw,openness)
        return w+openness*raw


def make(arm,s,device="cpu"):
    m=base.Policy(MATCH[arm],s)
    m.core.readout=GatedReadout(m.core.readout)
    assert sum(v.numel() for v in m.parameters())==26707
    assert sum(isinstance(z,nn.GRUCell) for z in m.modules())==1
    return m.to(device)


def sources():
    assert all(sha(PREV/f)==sig for f,sig in FROZEN.items())
    for stage in "BC":
        sealed(stage)
    return dict(**FROZEN,code=sha(Path(__file__)),protocol=sha(PLAN))


def readout_grads(m,val):
    r=m.core.readout
    parts=(*m.readout(),r.gate)
    g=torch.autograd.grad(val,parts,retain_graph=True)
    return flat(g[:2]),g[2],g[3]


def diag(m,val):
    d,n=[readout_grads(m,v.mean()) for v in val.chunk(2)]
    denom=float(d[0].norm()*n[0].norm())
    return dict(cos=float(d[0]@n[0])/denom if denom else None,
        side=float((.5*d[0].square().sum()+.5*n[0].square().sum()).sqrt()),
        common=float((.5*(d[0]+n[0])).norm()),odd=float((.5*(d[0]-n[0])).norm()),
        delta=float((.5*(d[1]+n[1])).norm()),gate=float((.5*(d[2]+n[2])).norm()))


def gate(device):
    tr,cache=base.data(),events()
    info=[]
    with meter() as count:
        for arm,ctrl in MATCH.items():
            ids=batch_plan(0,ctrl)[0][0]
            graph,occ=material_batch(tr,cache,ctrl,0,ids,device)
            m=make(arm,0,device)
            ref=base.Policy(ctrl,0).to(device)
            r=m.core.readout
            samples=[]
            r.capture=lambda w,v,g:samples.append(g.detach())
            hits=[]
            handle=m.core.memory.register_forward_hook(lambda *args:hits.append(1))
            e,p,ok,hist=costs(m,graph,occ)
            handle.remove()
            r.capture=None
            assert len(samples)==len(hits)==15 and all((v==.5).all() for v in samples)
            with torch.no_grad():
                e0,p0,_,hist0=costs(ref,graph,occ)
                assert torch.equal(e,e0) and torch.equal(p,p0)
                for x,y in zip(hist,hist0,strict=True):
                    assert torch.equal(x.x,y.x)
                    graph.coordinates().require_feasible(x.x)
            loss=e+SCALE*p
            d,n=[readout_grads(m,v.mean())[0] for v in loss.chunk(2)]
            w,v,k=readout_grads(m,loss.mean())
            torch.testing.assert_close(w,(d+n)/2,atol=1e-9,rtol=1e-7)
            torch.testing.assert_close(v,(d-n)/4,atol=1e-9,rtol=1e-7)
            assert not k.any() and v.norm()>0
            with torch.no_grad():
                # Nonzero directions here only probe the gradient and are never checkpointed.
                r.delta.copy_(torch.sin(torch.arange(33,dtype=torch.double)).to(device)*.017)
                r.gate.copy_(torch.cos(torch.arange(33,dtype=torch.double)).to(device)*.13)
            one=hist[0]
            co=graph.coordinates()
            def move(g,ob,x):
                a,_=m.decide(g,topology(g),g.coordinates(),x,ob,None)
                return a
            def target():
                y=project(one.x,move(graph,one.sol,one.x),co)
                co.require_feasible(y)
                return solve(graph,co,y,occ)["dissipation"].log().mean()
            x=target()
            delta,dk=torch.autograd.grad(x,(r.delta,r.gate))
            assert delta.norm()>0 and dk.norm()>0
            with torch.no_grad():
                direction=dk/dk.norm()
                previous=r.gate.clone()
                eps=1.e-5
                r.gate.copy_(previous+eps*direction)
                pos=target()
                r.gate.copy_(previous-eps*direction)
                neg=target()
                r.gate.copy_(previous)
                fd=(pos-neg)/(2*eps)
                torch.testing.assert_close(fd,dk@direction,rtol=2e-5,atol=1e-8)
                active=move(graph,one.sol,one.x)
                rev=replace(graph,edge_index=graph.edge_index.flip(1))
                alt=solve(rev,co,one.x,occ)
                torch.testing.assert_close(move(rev,alt,one.x),active,rtol=1e-8,atol=1e-9)
                ids=torch.arange(one.x.shape[1]-1,-1,-1,device=device)
                cols=("lengths","edge_mask","hematocrit","capillary_mask","q_min_capillary","d_init")
                perm=replace(graph,edge_index=graph.edge_index[:,:,ids],
                             **{col:getattr(graph,col)[:,ids] for col in cols})
                z=one.x[:,ids]
                permobs=solve(perm,perm.coordinates(),z,None if occ is None else occ[:,ids])
                torch.testing.assert_close(move(perm,permobs,z),active[:,ids],rtol=1e-8,atol=1e-9)
                assert not active[~graph.edge_mask].any()
            info.append(dict(arm=arm,loss=float(loss.mean().detach()),v0=float(v.norm()),
                             k0=float(k.norm()),dk=float(dk.norm()),fd=float(fd),memory=len(hits)))
    save(ROOT/f"gate_{device}.json",dict(signature=sources(),checks=info,device=device,
         calls=count,torch=str(torch.__version__)))
    print("GATED",device,info,count,flush=True)


def verified():
    a,b=(read(ROOT/f"gate_{d}.json") for d in ("cpu","cuda"))
    assert a["signature"]==b["signature"]==sources()
    for x,y in zip(a["checks"],b["checks"],strict=True):
        for k in ("loss","v0","dk","fd"):
            assert math.isclose(x[k],y[k],rel_tol=1e-7,abs_tol=1e-8)
    return dict(signature=a["signature"],gates=[sha(ROOT/f"gate_{d}.json") for d in ("cpu","cuda")])


def fit(arm,s):
    lock=verified()
    tr,cache=base.data(),events()
    ref=MATCH[arm]
    old_log=read(PREV/f"{ref}{s}"/"history.json")
    folder=ROOT/f"{arm}{s}"
    folder.mkdir(exist_ok=True)
    if (folder/"done.json").exists():
        meta=read(folder/"done.json")
        assert meta["lock"]==lock and sha(folder/"e24.pt")==meta["weights"]
        return
    m=make(arm,s).train()
    r=m.core.readout
    initial=state(m.state_dict())
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=1.e-4)
    plan=batch_plan(s,ref)
    log=[]
    resume=folder/"progress.pt"
    if resume.exists():
        z=torch.load(resume,weights_only=True)
        assert z["lock"]==lock and z["initial"]==initial
        m.load_state_dict(z["params"])
        opt.load_state_dict(z["optimizer"])
        log=z["log"]
    for i in range(len(log),192):
        ids,rate=plan[i]
        tic=perf_counter()
        graph,occ=material_batch(tr,cache,ref,i,ids)
        event=[] if occ is None else occ[:4].nonzero().tolist()
        prior=old_log[i]
        assert (i,ids.tolist(),rate,event)==(prior["step"],prior["ids"],prior["lr"],prior["event"])
        opt.param_groups[0]["lr"]=rate
        opt.zero_grad(set_to_none=True)
        with meter() as ledger:
            e,p,ok,hist=costs(m,graph,occ)
            stats=None
            if i//8 in (0,1,11,23):
                stats=dict(eff=diag(m,e),gap=diag(m,p))
            loss=(e+SCALE*p).mean()
            loss.backward()
        assert ledger["calls"]==16 and ledger["systems"]==128
        torch.testing.assert_close(*hist[0].sol["Q"].chunk(2),atol=1.e-8,rtol=1.e-8)
        vg,kg=float(r.delta.grad.norm()),float(r.gate.grad.norm())
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        if i==0:
            assert vg>0 and kg==0
            assert float(loss.detach())==prior["loss"] and float(e.detach().mean())==prior["eff"]
        opt.step()
        if i==0:
            assert not r.gate.any() and r.delta.norm()>0
        log.append(dict(step=i,ids=ids.tolist(),lr=rate,event=event,loss=float(loss.detach()),
              eff=float(e.detach().mean()),gap=float(p.detach().mean()),ok=int(ok.sum()),
              delta_grad=vg,gate_grad=kg,grad=float(norm),v=float(r.delta.detach().norm()),
              k=float(r.gate.detach().norm()),bias=float(r.gate[-1].detach()),solves=ledger,diag=stats,
              damaged=int(occ.sum()) if occ is not None else 0,seconds=perf_counter()-tic))
        if (i+1)%16==0:
            tmp=folder/"tmp.pt"
            torch.save(dict(params=m.state_dict(),optimizer=opt.state_dict(),log=log,
                            lock=lock,initial=initial),tmp)
            tmp.replace(resume)
            save(folder/"history.json",log)
            print(arm,s,(i+1)//8,round(sum(t["seconds"] for t in log),1),log[-1]["v"],log[-1]["k"],flush=True)
    assert verified()==lock and log[-1]["k"]>0 and log[-1]["v"]>0
    assert sum(v["damaged"] for v in log)==(768 if arm=="damage_gated" else 0)
    torch.save(m.state_dict(),folder/"e24.pt")
    save(folder/"done.json",dict(initial=initial,shared=m.initial,state=state(m.state_dict()),
             weights=sha(folder/"e24.pt"),history=sha(folder/"history.json"),
             seed=s,arm=arm,lock=lock,scale=SCALE,reference=ref,
             seconds=sum(v["seconds"] for v in log),solves=sum(v["solves"]["systems"] for v in log)))


def load(arm,s):
    root=ROOT/f"{arm}{s}"
    rec=read(root/"done.json")
    assert sha(root/"e24.pt")==rec["weights"] and rec["history"]==sha(root/"history.json")
    m=make(arm,s)
    assert state(m.state_dict())==rec["initial"] and m.initial==rec["shared"]
    m.load_state_dict(torch.load(root/"e24.pt",weights_only=True))
    assert state(m.state_dict())==rec["state"]
    return m.eval().requires_grad_(False)


def seal():
    lock=verified()
    runs={}
    for arm,ctrl in MATCH.items():
        for s in SEEDS:
            key=f"{arm}{s}"
            rec=read(ROOT/key/"done.json")
            assert rec["lock"]==lock and rec["solves"]==24576
            ref=read(PREV/f"{ctrl}{s}"/"done.json")
            assert ref["shared_start"]==rec["shared"] and ref["scale"]==rec["scale"]
            log=read(ROOT/key/"history.json")
            old_log=read(PREV/f"{ctrl}{s}"/"history.json")
            assert len(log)==192 and log[0]["loss"]==old_log[0]["loss"]
            for v,r in zip(log,old_log,strict=True):
                assert all(v[k]==r[k] for k in ("ids","step","event","damaged","lr"))
            load(arm,s)
            runs[key]=rec
    save(ROOT/"sealed.json",dict(lock=lock,runs=runs))
    print("SEALED",sha(ROOT/"sealed.json"))


if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1]=="gate":
        gate(sys.argv[2])
    elif sys.argv[1]=="fit":
        fit(sys.argv[2],int(sys.argv[3]))
    elif sys.argv[1]=="seal":
        seal()
    else:
        raise ValueError(sys.argv)

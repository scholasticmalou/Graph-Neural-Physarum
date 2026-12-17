"""Frozen, paired X15/X17 factor exchange; N300 synthetic event histories only."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,os.environ["GENFP_X17"])
import p2_x17_eval as price
from p2_x17_model import (prior,prev,old,ops,torch,np,Price,design,control,read,
                          sha,save,state,write)
from p2_x17_fit import load

SPEC=ROOT/"GENFP_MICRO_HISTORY_CROSS_2026-12-15.md"
FROZEN="0f2dc6574f6653d58b79ea4c254004b38b9a6f64b877ffdd8d252154791bf32d"
CHECK="9a0e5c5df8e7fb556b33fc6bd9dc18c755ea4c9d2b00b6dc3176a755d13f82cf"
assert sha(SPEC)==FROZEN and sha(price.OUT/"complete.json")==CHECK
assert read(price.OUT/"complete.json")["lock"]==price.contract()
OUT,RAW=ROOT/"audit",ROOT/"fields"
ARMS=["".join(t) for t in product("RP",repeat=3)]
POINTS=[k[:2] for k in ARMS[::2]]
EPS=1.e-6


def stamp():
    return dict(parent=CHECK,ratio=price.PARENT,spec=FROZEN,code=sha(Path(__file__)))


def get(seed,host):
    graphs,info=prev.get_graphs(300)
    g,_,mask=graphs["event"]
    r,p=prior.load("ratio10",seed),load(seed)
    assert state(r.direction.base.state_dict())==state(p.base.state_dict())
    assert not any(v.requires_grad for m in (r,p) for v in m.parameters())
    if host=="R":
        parent,key=prior,f"ratio10{seed}"
        path=prior.FULL/key/"300_event.npz"
    else:
        parent,key=price,f"price{seed}_event"
        path=price.FULL/(key+"_300_event.npz")
    ref=parent.OUT/(key+".json")
    assert sha(ref)==read(parent.OUT/"complete.json")["jobs"][key]
    doc=read(ref)
    assert (doc["full"] if host=="R" else doc["weight"])==state((r if host=="R" else p).state_dict())
    item=doc["fields"]["300_event"]
    assert info["keys"]==item["history"] and info["events"]==item["events"]
    assert sha(path)==item["raw"]
    fields="x Q P G ok power source full theta alpha change hidden proposal features error move".split()
    with np.load(path) as z:
        data={k:torch.from_numpy(z[k]) for k in fields}
    return r,p,g,mask,data,item


class Replay:
    def __init__(self,seed,host):
        self.r,self.p,g,self.mask,self.d,self.meta=get(seed,host)
        self.g,self.host=g,host
        self.flow,self.co,self.top=ops.Flow(g),g.coordinates(),ops.topology(g)
        self.pm=old.passive_mask(g)
        self.w=dict(R=self.r.views(g.batch_size),P=tuple(
            a[None].expand(g.batch_size,*a.shape) for a in self.p.head["step"].parameters()))
        self.err=dict(point=0.,volume=0.,power=0.,flow=0.,equilibrium=0.)
        self.frames={}
        self.data={}

    def margin(self,q):
        return ((q.abs()-self.flow.min+EPS)/self.flow.scale).masked_fill(~self.flow.cap,torch.inf)

    def start(self,t):
        d=self.d
        x=d["x"][t]
        prev_sol=ops.exact_state(d,t-1,self.flow)
        hist=old.parent.realized_preview(self.flow,self.g,self.co,d["x"][t-1],x,prev_sol)
        return x,ops.exact_state(d,t,self.flow),d["hidden"][t-1],d["features"][t-1,...,0],hist

    def decide(self,t,now,check):
        g,top,co,flow=self.g,self.top,self.co,self.flow
        x,sol,h0,last,hist=now
        net=self.r.direction
        s,f,h=ops.propose(net.base,g,top,co,x,sol,h0)
        _,previous,a=old.parent.decide(net.dose,"err","sq",g,flow,co,x,h,sol,s,f,last,hist,True)
        u,change,_=net.adjustment(top,flow,sol,x,a,self.pm)
        rank,feat=design(g,flow,top,sol,x,self.pm,a)
        torch.testing.assert_close(rank,u,atol=1.e-10,rtol=0)
        alt=10*self.p.head["coord"](feat).squeeze(2).tanh().masked_fill(~flow.edge,0.)
        score=dict(R=u+change,P=u+alt)
        native,_=Price.apply(s,f,score["P"])
        B=ops.tv(s,f)
        assert B.min()>1.e-14
        theta=dict(R=a["theta"],P=ops.tv(native,s)/B)
        y={}
        alphas={}
        for pair in POINTS:
            i,j=pair
            v=old.settle(s,f,score[j],theta[i])
            ops.check_mass(v,s,f,theta[i])
            co.require_feasible(v)
            if pair=="PP":
                torch.testing.assert_close(v,native,rtol=0,atol=3.e-12)
                v=native
            y[pair]=v
            preview=old.parent.realized_preview(flow,g,co,x,v,sol)
            m=(sol["Q"].abs()-flow.min+EPS)/flow.scale
            features=control(old.features(g,flow,sol,x,v,preview,a,m)[0],"ratio10")
            for k in "RP":
                alphas[pair+k]=old.readout(self.w[k],features,"state")
        if check:
            d,host=self.d,self.host
            for k,v in dict(source=s,full=f,hidden=h,theta=theta[host],proposal=y[host*2],
                            error=a["error"],features=a["features"],alpha=alphas[host*3],
                            change=change if host=="R" else alt).items():
                torch.testing.assert_close(v,d[k][t],rtol=2.e-8,atol=2.e-9,msg=lambda s:k+" "+s)
        return y,theta,alphas,h,previous

    def step(self,mode,t,arm,now,dec,amount=None,check=False):
        g,co,flow=self.g,self.co,self.flow
        x,sol=now[:2]
        y,theta,alphas,h,previous=dec
        proposal=y[arm[:2]]
        plan=ops.tv(x,proposal)
        alpha=alphas[arm] if amount is None else amount/plan
        assert alpha.min()>0 and alpha.max()<=1.+1.e-11
        point=x+alpha[:,None]*(proposal-x)
        move=ops.tv(x,point)
        if amount is not None:
            self.err["volume"]=max(self.err["volume"],float((amount-move).abs().max()))
            torch.testing.assert_close(amount,move,atol=3.e-12,rtol=0)
        after=ops.solved(g,co,self.mask,point)
        power=after["dissipation"]*ops.POWER
        resid=flow.net(after["Q"])-g.node_inflow.masked_fill(~flow.free,0.)
        self.err["equilibrium"]=max(self.err["equilibrium"],float(resid.abs().max()))
        assert self.err["equilibrium"]<1.e-8
        torch.testing.assert_close(flow.drop(after["P"])*after["G"],after["Q"],atol=1.e-8,rtol=1.e-9)
        m0,m1=self.margin(sol["Q"]),self.margin(after["Q"])
        if check:
            d=self.d
            for name,z,k in [("point",point,"x"),("power",power,"power"),("flow",after["Q"],"Q")]:
                self.err[name]=max(self.err[name],float((z-d[k][t+1]).abs().max()))
                torch.testing.assert_close(z,d[k][t+1],atol=1.e-8 if name!="point" else 1.e-10,rtol=1.e-8)
            assert torch.equal(m1.amin(1)>=0,d["ok"][t+1])
        target=self.margin(self.d["Q"][t+1]).argmin(1)
        row=dict(before=m0.amin(1),margin=m1.amin(1),target=target,
            pre_target=m0.gather(1,target[:,None]).flatten(),post_target=m1.gather(1,target[:,None]).flatten(),
            bottom=m1.argmin(1),bad=(m1<0).sum(1),new=((m0>=0)&(m1<0)).sum(1),
            power=power,start=sol["dissipation"]*ops.POWER,move=move,planned=plan,
            alpha=alpha,theta=theta[arm[0]],actual=self.d["move"][t])
        key=f"{mode}/{arm}"
        self.data.setdefault(key,[]).append(row)
        frame={k:after[k] for k in ("P","Q","G")}
        self.frames.setdefault(key,[]).append(dict(x=point,**frame))
        if mode=="follow" and t<14:
            prior=old.parent.realized_preview(flow,g,co,x,point,sol)
            return point,after,h,previous,prior

    def audit(self,mode):
        net=self.r.direction.base
        # Unlike the 16-state training guard, this audit checks each native solve
        # without refinement, and verifies the exact branch-specific cost below.
        with old.certified_path_inputs(net,self.pm),ops.count() as count:
            if mode=="same":
                for t in range(10,15):
                    now=self.start(t)
                    dec=self.decide(t,now,True)
                    tv=torch.stack([self.d["move"][t]]+[ops.tv(now[0],v) for v in dec[0].values()]).amin(0)
                    for pair in POINTS:
                        self.step("equal",t,pair,now,dec,tv)
                    for arm in ARMS:
                        self.step(mode,t,arm,now,dec,check=arm==self.host*3)
            else:
                for arm in ARMS:
                    now=self.start(10)
                    for t in range(10,15):
                        check=arm==self.host*3
                        dec=self.decide(t,now,check or t==10)
                        now=self.step(mode,t,arm,now,dec,check=check)
        assert count["all_systems"]==count["equilibria"]==self.g.batch_size*5*(12 if mode=="same" else 8)
        assert count["adjoints"]==0 and count["peak_mass"]<1.e-8
        return dict(calls=dict(count),fixes=0,error=self.err)


def packed(group):
    arrays={tag+"/"+k:v for tag,rr in group.items() for k,v in ops.compress(rr).items()}
    assert all(torch.isfinite(v).all() for v in arrays.values())
    return arrays


@torch.no_grad()
def worker(job):
    torch.set_num_threads(1)
    seed,host,mode=job
    key=f"{host}{seed}_{mode}"
    meta=OUT/(key+".json")
    raw=RAW/(key+".npz")
    if meta.exists():
        rec=read(meta)
        assert rec["lock"]==stamp() and rec["raw"]==sha(raw) and rec["hash"]==sha(meta.with_suffix(".npz"))
        return key,sha(meta)
    a=Replay(seed,host)
    before=[state(z.state_dict()) for z in (a.r,a.p)]
    begin=perf_counter()
    cost=a.audit(mode)
    cost["seconds"]=perf_counter()-begin
    assert before==[state(z.state_dict()) for z in (a.r,a.p)]
    np.savez(raw,**{k:v.numpy() for k,v in packed(a.frames).items()})
    save(meta,dict(lock=stamp(),origin=a.meta,raw=sha(raw),cost=cost,weights=before,
                   hash=write(meta.with_suffix(".npz"),packed(a.data))))
    print("verified",key,cost,flush=True)
    return key,sha(meta)


if __name__=="__main__":
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    RAW.mkdir(exist_ok=True)
    assert not (OUT/"complete.json").exists()
    tasks=list(product((0,1),"RP",("same","follow")))
    with ProcessPoolExecutor(8) as pool:
        checks=dict(pool.map(worker,tasks))
    for k,v in checks.items():
        assert v==sha(OUT/(k+".json"))
    save(OUT/"complete.json",dict(lock=stamp(),jobs=checks))
    print("COMPLETE",sha(OUT/"complete.json"))

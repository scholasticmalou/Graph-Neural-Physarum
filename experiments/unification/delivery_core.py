"""Frozen single-intervention replays; no change of equilibrium or true objective."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
import csv
import os
import sys
import time

HERE=Path(__file__).resolve().parent
U8=Path(os.environ["GENFP_U8"])
sys.path.insert(0,str(U8))
from goal_core import digest, read, save, make, graph, torch, np, condition
from goal_eval import load, seal, WEIGHTS

SPEC=HERE/"GENFP_U9_DELIVERY_2026-12-16.md"
CUTS=(2,3,5)
ARMS=("common","opposite","hidden","trend","error")
OUT=HERE/"paired"
LOCKS={"paired/seal.json":"2ea8a8b073f8032c455c11c1a20b19de8da535ed1488568bf2b8f2a4deea538c",
       "fit/seal.json":"576f2b6bdc29f11a4ad19067ed67175fbe637b7709cb6a12f4d7aef8f8fec3e5",
       "transfer/seal.json":"3cebeb89620ee89f73e95f09bc3c0f4ee6100da9a860c0b73322c135b5c69ed3"}


def pin():
    assert __debug__
    assert all(digest(U8/f)==sig for f,sig in LOCKS.items())
    assert seal()==read(U8/"paired/seal.json")["lock"]
    return dict(upstream=LOCKS,spec=digest(SPEC),core=digest(Path(__file__)))


def tv(x,y):
    return (x-y).abs().sum(1)*.5


def paired_other(hidden):
    return torch.cat(hidden.chunk(2)[::-1],0)


def intervene(net,eq,co,x,h,arm):
    """Only override what reaches the drive. The slope must see the original fields."""
    original=eq.transport.power_weight.clone()
    handle=None
    if arm in ("common","opposite"):
        def change(_,args):
            pair,z,mask=args
            w=pair.power_weight
            alternate=1-w if arm=="opposite" else torch.full_like(w,.5)
            return replace(pair,power_weight=alternate),z,mask
        handle=net.drive.register_forward_pre_hook(change)
    elif arm=="hidden":
        h=replace(h,hidden=paired_other(h.hidden))
    elif arm in ("trend","error"):
        m=eq.service.margin(eq.state)
        h=replace(h,**{("margin" if arm=="trend" else "predicted"):m})
    else:
        assert arm=="base"
    try:
        y,h1,out=net(eq,co,x,h)
    finally:
        if handle is not None:
            handle.remove()
    assert torch.equal(original,eq.transport.power_weight)
    co.require_feasible(y)
    assert torch.isfinite(h1.hidden).all()
    return y,h1,out


class Replay:
    def __init__(self,panel,net):
        self.panel=panel
        self.net=net
        self.count=Counter()

    def fields(self,x,active):
        eq,p,u=self.panel.solve(x,active)
        self.count["balances"]+=len(x)
        gap=(eq.state.p-eq.service.limit).masked_fill(~eq.service.mask,0.).relu().amax(1)
        return eq,dict(power=p,source=u,gap=gap)

    def act(self,eq,x,h,arm):
        before=eq.response.calls.copy()
        result=intervene(self.net,eq,self.panel.co,x,h,arm)
        c=eq.response.calls
        assert c["forward"]-before["forward"]==4*len(x)
        assert c["transpose"]-before["transpose"]==2*len(x)
        self.count["updates"]+=len(x)
        return result

    def run(self,k,x,h,mode):
        trace=[]
        for t in range(k-1,16):
            eq,row=self.fields(x,t<15)
            row["x"]=x
            trace.append(row)
            if t==15:
                break
            arm="base"
            if mode=="common23":
                if t in (1,2):
                    arm="common"
            elif t==k-1:
                arm=mode
            y,h1,out=self.act(eq,x,h,arm)
            if t==k-1:
                first=dict(proposal=out["proposal"],theta=out["theta"],alpha=out["alpha"],
                           y=y,forecast=h1.predicted)
            if mode=="base":
                self.saved[t+1]=(x,h,out,y,h1)
            if t==k-1 and mode!="base":
                _,_,old,orig,old_h1=self.saved[k]
                if arm in ("common","opposite"):
                    assert torch.equal(h1.hidden,old_h1.hidden)
                if arm in ("trend","error"):
                    for name in ("s","f"):
                        assert torch.equal(out[name],old[name])
                if arm=="hidden" and k==2:
                    assert torch.equal(orig,y)
            x,h=y,h1
        return {k:torch.stack([row[k] for row in trace]) for k in trace[0]},first

    def canonical(self):
        self.saved={}
        trace,_=self.run(1,self.panel.x,None,"base")
        assert torch.equal(self.saved[2][1].hidden,paired_other(self.saved[2][1].hidden))
        assert torch.equal(self.saved[2][1].margin,paired_other(self.saved[2][1].margin))
        return trace

    def match(self,x,a,b):
        ma,mb=tv(x,a),tv(x,b)
        target=torch.minimum(ma,mb)
        result=dict(tv_ref=ma,tv_alt=mb,amount=target)
        points=[]
        for name,y,m in (("ref",a,ma),("alt",b,mb)):
            z=x+(y-x)*(target/m.masked_fill(m==0,1.))[:,None]
            self.panel.co.require_feasible(z)
            torch.testing.assert_close(tv(x,z),target,rtol=1e-9,atol=1e-11)
            _,r=self.fields(z,False)
            result.update({key+"_"+name:v for key,v in r.items()})
            points.append(z)
        result["reroute"]=tv(*points)
        return result


def fixture(n,seed,tight,block):
    key=f"early{seed}_{n}_{int(tight)}"
    archive=U8/"paired"/key
    assert digest(archive.with_suffix(".json"))==read(U8/"paired/seal.json")["logs"][key]
    assert digest(archive.with_suffix(".npz"))==read(archive.with_suffix(".json"))["raw"]
    ids=np.arange(8)+(817000 if n==24 else 818000)+block*8
    panel=make([graph(int(i),n) for i in ids],[tight]*8)
    r=Replay(panel,load("early",seed))
    base=r.canonical()
    with np.load(archive.with_suffix(".npz")) as a:
        def old(k):
            return torch.from_numpy(a[k][block,:,:16])
        width=panel.x.size(1)
        err=float((old("x")[:,:,:width]-base["x"]).abs().max())
        assert err<1e-8,err
        assert torch.equal(old("violation")<=1.e-6,base["gap"]<=1.e-6)
        for k,l in (("power","power"),("potential","source"),("violation","gap")):
            torch.testing.assert_close(old(k),base[l],atol=1e-7,rtol=1e-7)
    return r,base,ids,err


def summary_file(dest,records,packet,lock,extra):
    np.savez_compressed(dest.with_suffix(".npz"),**packet)
    with dest.with_suffix(".csv").open("w") as fh:
        w=csv.DictWriter(fh,fieldnames=records[0],lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    stats=dict(lock=lock,table=digest(dest.with_suffix(".csv")),raw=digest(dest.with_suffix(".npz")),
               rows=len(records),extra=extra)
    save(dest.with_suffix(".json"),stats)
    return dest.name,digest(dest.with_suffix(".json"))


def exists(dest,lock):
    path=dest.with_suffix(".json")
    if not path.exists():
        return False
    record=read(path)
    assert record["lock"]==lock and record["table"]==digest(dest.with_suffix(".csv"))
    assert record["raw"]==digest(dest.with_suffix(".npz"))
    return True

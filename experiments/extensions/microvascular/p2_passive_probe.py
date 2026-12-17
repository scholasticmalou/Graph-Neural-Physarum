"""X5b. Frozen decision interventions, with current-state head and no parameter update."""
import json
import os
from dataclasses import fields, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from p2_factors import (ops, Frozen, head, state, count, check_ledger, rollout, objectives, sha,
                        read, save, X3)
from p2_factors_admit import census
from p2_passive import certified_path_inputs, passive_mask
from p2_passive_gate import OUT
from p2_passive_replay import passed, payload

EPS = .01
BLOCK = 28


def dataset(seed):
    graphs, masks, keys = zip(*census(seed))
    g = replace(graphs[0], **{f.name:torch.cat([getattr(y,f.name) for y in graphs],0)
          for f in fields(graphs[0]) if torch.is_tensor(getattr(graphs[0],f.name))})
    tag = np.asarray([[v["graph"], v["edge"], int(v["side"]=="N")] for batch in keys for v in batch])
    assert tag.shape == (504,3)
    return g, torch.cat(masks,0), tag


class FrozenProbe:
    def __init__(self,arm,seed,device):
        torch.set_num_threads(1)
        self.arm = arm
        self.seed = seed
        self.name = arm+str(seed)
        self.device = device
        self.folder = OUT/("b_"+self.name)
        self.root = passed()
        self.m = Frozen(seed).to(device)
        self.net = head(seed).eval().requires_grad_(False).to(device)
        self.digests = (state(self.m.state_dict()),state(self.net.state_dict()))
        g, mask, key = dataset(seed)
        self.g = g.to(device)
        self.occ = mask.to(device)
        self.cert = passive_mask(g).to(device)
        with np.load(OUT/("census_"+self.name+".npz")) as src:
            self.data = {k[6:]:src[k] for k in src if k.startswith("clean_")}
            assert np.array_equal(key,src["key"]) and np.array_equal(self.cert.cpu().sum(1),src["blocked"])
        self.key = key
        self.history = read(X3/self.name/"history.json")
        self.design = self.data["design"]
        assert self.design.shape == (504,15,17)
        self.baseline = dict(key=key,design=self.design)
        self.info = dict(arm=arm,seed=seed,source=self.root,device=device,state=self.digests,
                         delta=EPS,engine=sha(Path(__file__)))

    def check(self):
        assert (state(self.m.state_dict()),state(self.net.state_dict()))==self.digests
        assert not self.net.merge[-1]._forward_hooks
        assert not self.m.core.service_paths._forward_pre_hooks

    @torch.no_grad()
    def simulate(self, ids, change=None, vector=None):
        assert (change is None) != (vector is None)
        g = self.g.slice(ids)
        draws = torch.as_tensor(change if vector is None else vector,
                                dtype=torch.float64, device=self.device)
        assert draws.shape == (len(ids),15 if vector is None else 17)
        def inject(module,args,logit):
            assert not logit.any()
            j = len(calls)
            calls.append(j)
            if vector is None:
                # The final layer is exactly zero at E0. Set only its scalar output.
                return torch.logit(.5+draws[:,j:j+1])
            return (args[0]*draws[:,:16]).sum(1,keepdim=True)+draws[:,16:]
        calls = []
        if self.device=="cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        handle = self.net.merge[-1].register_forward_hook(inject)
        try:
            with certified_path_inputs(self.m,self.cert[ids]), count() as cost:
                e,r,ok,actions,frames=rollout(self.m,self.net,self.arm,g,self.occ[ids],True,True)
        finally:
            handle.remove()
        check_ledger(cost,len(ids))
        assert len(calls)==15
        val = objectives(e,r)
        control = ops.compress(actions)
        raw = ops.compress(frames)
        if vector is None:
            torch.testing.assert_close(control["theta"].T,.5+draws,rtol=0.,atol=2.e-15)
        if self.device=="cuda":
            torch.cuda.synchronize()
        elapsed = perf_counter()-start
        meta = dict(cost=cost,seconds=elapsed)
        # Keep the entire post-intervention physical record on the lab host.
        fields0={"x":raw["x"],"P":raw["P"],"Q":raw["Q"],"deficit":raw["cap_deficit"],
                 "G":raw["G"],"power":raw["power"],"s":control["source"],"f":control["full"]}
        tv = .5*(raw["x"][1:]-raw["x"][:-1]).abs().sum(-1)
        data = dict(old=val["old"],time=val["time"],rho=r.T,energy=e.T,ok=ok.T,
                    dose=control["theta"].T,move=tv.T,exchange=control["B"].T)
        assert all(torch.isfinite(v).all() for v in [*fields0.values(),*data.values()])
        return ({k:v.cpu().numpy() for k,v in data.items()},
                {k:v.transpose(0,1).contiguous().cpu().numpy() for k,v in fields0.items()},meta)

    def coordinates(self, start, n=BLOCK):
        keys=np.arange(start,start+n)
        ids=np.repeat(keys,31)
        path=np.r_[np.zeros((1,15)),-EPS*np.eye(15),EPS*np.eye(15)]
        data, raw, meta=self.simulate(ids,change=np.tile(path,(n,1)))
        data={k:v.reshape(n,31,*v.shape[1:]) for k,v in data.items()}
        deviations={}
        for k,ref in (("ok","ok"),("energy","e"),("rho","rho"),("old","old_criterion"),
                      ("time","time_criterion")):
            y,z=data[k][:,0],self.data[ref][keys]
            if k=="ok":
                assert np.array_equal(y,z), (self.name,start,k,int(np.sum(y!=z)))
            else:
                deviations[k]=float(abs(y-z).max())
                np.testing.assert_allclose(y,z,rtol=1.e-7,atol=1.e-7)
        x=raw["x"].reshape(n,31,16,-1)
        err=0.
        for j in range(15):
            for i in (1+j,16+j):
                err=max(err,float(abs(x[:,i,:j+1]-x[:,0,:j+1]).max()))
                effect=abs(x[:,i,j+1]-x[:,0,j+1]).sum(1)*.5
                np.testing.assert_allclose(effect,EPS*data["exchange"][:,0,j],rtol=0.,atol=2.e-11)
        assert err<1.e-11,err
        meta.update(baseline=deviations,history=err)
        return data,dict(index=ids,**raw),meta

    def batches(self):
        at={tuple(v):i for i,v in enumerate(self.key)}
        batches=[]
        mates=[]
        for i,cur in enumerate(self.history):
            events=dict(cur["event"])
            batches.append([at[g,events.get(j,-1),side] for side in (0,1) for j,g in enumerate(cur["ids"])])
            other=next((i+j)%192 for j in range(1,192)
                       if not set(self.history[(i+j)%192]["ids"]).intersection(cur["ids"]))
            mates.append(other)
        batches=np.asarray(batches)
        both=np.stack([batches,batches[mates]],1)
        assert both.shape==(192,2,8)
        assert all(set(self.key[u,0]).isdisjoint(self.key[v,0]) for u,v in both)
        return both,np.asarray(mates)

    def directions(self, source):
        analytic=self.data["time_action"]
        numeric=(source["time"][:,16:]-source["time"][:,1:16])/(2*EPS)
        dv=np.einsum("ijt,ijk->ikt",self.design,np.stack([analytic,numeric],axis=-1))/4
        np.testing.assert_allclose(dv[:,0],self.data["time_param"],rtol=1.e-8,atol=1.e-7)
        pairs,mates=self.batches()
        idx=pairs[:,0]
        u=dv[idx]
        mag=np.linalg.norm(u,axis=-1,keepdims=True)
        unit=u/np.where(mag>0,mag,1.)
        # Within each factor, raw sum or sum of equal-norm contributions.
        v=np.stack([u,unit],axis=3).sum(1).reshape(192,4,17)
        projected=np.einsum("bnkt,bat->bnka",self.design[idx],v)/4
        rms=np.sqrt((projected**2).mean(axis=(1,2)))
        assert (rms>0.).all()
        direction=-EPS*v/rms[:,:,None]
        speed=np.einsum("bnkt,bat->bnka",self.design[idx],direction)/4
        np.testing.assert_allclose(np.sqrt((speed**2).mean(axis=(1,2))),EPS,atol=1.e-12)
        return dict(ids=pairs,mates=mates,direction=direction,analytic=analytic,finite=numeric,
                    vectors=dv,raw_rms=rms)

    def aggregate(self, info, start, n=6):
        sl=slice(start,start+n)
        shape=(n,2,4,2,8)
        ids=np.broadcast_to(info["ids"][sl,:,None,None,:],shape).flatten()
        vec=info["direction"][sl,None,:,None,None,:]
        signs=np.array([1.,-1.]).reshape(1,1,1,2,1,1)
        vectors=np.broadcast_to(vec*signs,(*shape,17)).reshape(-1,17).copy()
        data, raw, meta=self.simulate(ids,vector=vectors)
        res={k:v.reshape(*shape,*v.shape[1:]) for k,v in data.items()}
        return res,dict(index=ids,**raw),meta

    def partition(self, group, start, size, compute):
        prefix = self.folder/f"{group}_{start:03d}"
        receipt, measures, fields0 = [prefix.with_suffix(ext) for ext in (".json",".npz",".full.npz")]
        if receipt.is_file():
            old = read(receipt)
            assert old["lock"] == self.info and sha(measures)==old["metrics"] and sha(fields0)==old["fields"]
            return old,measures
        data,raw,meta = compute()
        compact = payload(measures,data)
        temp=prefix.with_suffix(".partial.npz")
        np.savez(temp,**raw)
        temp.replace(fields0)
        assert meta["cost"]["all_systems"] == size*16
        report=dict(lock=self.info,metrics=compact,fields=sha(fields0),run=meta)
        save(receipt,report)
        print(self.name,group,start,round(meta["seconds"],2),meta.get("baseline",""),flush=True)
        return report,measures

    def collect(self,which):
        out={}
        entries=[]
        if which=="head":
            single=read(self.folder/"one.json")
            src=self.folder/"one.npz"
            assert single["lock"] == self.info and single["data"]==sha(src)
            with np.load(src) as yy:
                d=self.directions(yy)
            out.update(d)
            block=6
            offsets=range(0,192,block)
            trials=block*2*4*2*8
            make=lambda i:self.aggregate(d,i,block)
        else:
            block=BLOCK
            offsets=range(0,len(self.key),block)
            trials=block*31
            make=lambda i:self.coordinates(i,block)
        for start in offsets:
            entries.append(self.partition(which,start,trials,lambda:make(start)))
        for record,path in entries:
            with np.load(path) as contents:
                for k in contents:
                    out.setdefault(k,[]).append(contents[k])
        merged={k:np.concatenate(v) if isinstance(v,list) else v for k,v in out.items()}
        self.check()
        digest=payload(self.folder/(which+".npz"),merged)
        meta=dict(lock=self.info,batches=[j for j,p in entries],data=digest,
                  systems=sum(j["run"]["cost"]["all_systems"] for j,p in entries),
                  seconds=sum(j["run"]["seconds"] for j,p in entries))
        assert meta["systems"]==dict(one=504*31*16,head=192*2*4*2*8*16)[which]
        save(self.folder/(which+".json"),meta)
        print(self.name,which,"complete",digest,meta["systems"],flush=True)


def pilot(arm,seed):
    results=[]
    for device in ("cpu","cuda"):
        task=FrozenProbe(arm,seed,device)
        data,raw,stats=task.coordinates(0)
        print("gate",arm,seed,device,stats,flush=True)
        scratch=np.zeros((504,31))
        scratch[:,16:]=task.data["time_action"]*(2*EPS)
        dirs=task.directions({"time":scratch})
        samples,_,headrun=task.aggregate(dirs,0)
        np.testing.assert_allclose(samples["time"][:,:,0],samples["time"][:,:,2],rtol=1.e-6,atol=1.e-7)
        task.check()
        results.append((data,samples,stats,headrun))
    cmp={}
    for i,key in enumerate(("single","batch")):
        a,b=[r[i] for r in results]
        cmp[key]={}
        for k in ("dose","time","old","energy","rho","ok"):
            delta=float(np.abs(a[k].astype(float)-b[k].astype(float)).max())
            cmp[key][k]=delta
            assert delta < 1.e-6,(arm,seed,key,k,delta)
    return dict(arm=arm,seed=seed,checks=cmp,device_cost={dev:q[2:] for dev,q in zip(("cpu","cuda"),results)})


if __name__=="__main__":
    import sys
    torch.set_num_threads(1)
    code=sha(Path(__file__))
    a=passed()
    mode=sys.argv[1]
    if mode=="gate":
        results=[pilot(arm,0) for arm in ("h","sq")]
        save(OUT/"b_gate.json",dict(source=a,code=code,tests=results))
    elif mode=="run":
        device=sys.argv[2]
        guard=read(OUT/"b_gate.json")
        assert (guard["source"],guard["code"])==(a,code)
        for key in sys.argv[3:]:
            assert key in ("h0","h1","sq0","sq1")
            task=FrozenProbe(key[:-1],int(key[-1]),device)
            task.folder.mkdir(exist_ok=True)
            task.collect("one")
            task.collect("head")
    else:
        raise ValueError(mode)

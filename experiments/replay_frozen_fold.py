"""Post-hoc interventions on frozen policies. Never write to the prior run."""
from pathlib import Path
import json
import sys

import torch

from evaluate_demand_release import locked,score,TOL
from train_demand_release import (ADAPTER,blocks,case,enable_strict_determinism,fields,
    prefix,prepare_topology,propose,sha256_tensors,tv)


class Replay:
    def __init__(self,block,ids,mode,models):
        old,g,x0,x=case(block,ids,mode)
        self.g,self.c,self.x=g,ADAPTER.coordinates(g),x
        self.critical=block["critical"][ids]
        self.top=prepare_topology(g)
        self.orig=score(g,self.c,x)[0]>TOL
        self.obs=fields(g,self.c,self.top,x)
        self.state={}
        for k,m in models.items():
            h=prefix(m,old,x0,x,self.c,self.top)
            self.state[k]=(m,m.bind_graph(g,self.top),h)

    def walk(self,k,scale=1.,*,head="all",first_only=False,record=True):
        m,policy,h=self.state[k]
        x=self.x
        moved=x.new_zeros(len(x))
        trace=[]
        for j in range(15):
            obs=self.obs if not j else fields(self.g,self.c,self.top,x)
            base,h=policy(obs,self.top,h,self.c,x,self.x)
            a=base
            if hasattr(m,"market") and head!="off":
                b,p=m.market(base,h,obs,self.top)
                a=(b if head=="all" else base)+p/2
            if not j:
                first=a
            y=propose(x,a if j and first_only else a*scale,self.c)
            moved+=tv(x,y)
            x=y
            if record:
                trace.append(y)
        if not record:
            return moved
        return self.summarize(trace),first,trace[0]

    def summarize(self,trace):
        states=[score(self.g,self.c,y) for y in trace]
        deficit=torch.stack([s[0] for s in states])
        high=deficit.amax(-1)
        new=(deficit>TOL)&~self.orig[None]
        moves=torch.stack([tv(x,y) for x,y in zip([self.x]+trace[:-1],trace,strict=True)])
        return [dict(first=bool(high[0,i]<=TOL),first_new=bool(new[0,i].any()),
                     first_target=bool(((deficit[0,i]<=TOL)|~self.orig[i]).all()),
                     first_depth=float(high[0,i]),ok=bool(high[-1,i]<=TOL),
                     target=bool(((deficit[-1,i]<=TOL)|~self.orig[i]).all()),
                     new=bool(new[:,i].any()),tight_lost=bool((new[:,i]&self.critical[i]).any()),
                     area=float(high[:,i].sum()),diss=float(states[-1][1][i]),
                     total_tv=float(moves[:,i].sum()),net=float(tv(self.x,trace[-1])[i]),
                     moves=moves[:,i].tolist(),depth=high[:,i].tolist(),final=trace[-1][i].tolist())
                for i in range(len(self.x))]

    def first_match(self,logits,target,limit):
        lo=torch.zeros_like(target)
        hi=torch.full_like(target,limit)
        for _ in range(30):
            mid=(hi+lo)*.5
            low=tv(self.x,propose(self.x,logits*mid[:,None],self.c))<target
            lo,hi=torch.where(low,mid,lo),torch.where(low,hi,mid)
        alpha=(lo+hi)*.5
        y=propose(self.x,logits*alpha[:,None],self.c)
        assert (tv(self.x,y)-target).abs().max()<1e-7
        return alpha,y

    def full_match(self,k,raw,target):
        lo=torch.zeros_like(target)
        hi=torch.ones_like(target)
        # A sign-changing bracket suffices even when the closed loop is nonmonotone.
        best=hi.clone()
        err=(raw-target).abs()
        bracket=raw>=target
        if not bracket.all():
            for f in (.95,.9,.8,.7,.6,.5,.4,.3,.2,.1):
                mid=hi.new_full(hi.shape,f)
                amount=self.walk(k,mid[:,None],record=False)
                found=(~bracket)&(amount>=target)
                hi=torch.where(found,mid,hi)
                bracket|=found
                if bracket.all():
                    break
        for _ in range(22):
            mid=(lo+hi)*.5
            amount=self.walk(k,mid[:,None],record=False)
            diff=(amount-target).abs()
            update=diff<err
            best=torch.where(update,mid,best)
            err=torch.minimum(err,diff)
            low=amount<target
            lo,hi=torch.where(low,mid,lo),torch.where(low,hi,mid)
            if (err[bracket]<2e-6).all():
                break
        return best,err,bracket


def verify(records,ref):
    for a,b in zip(records,ref,strict=True):
        for k in ("first","ok","new","target","tight_lost"):
            assert a[k]==b[k],k
        for k in ("total_tv","net","area","diss"):
            assert abs(a[k]-b[k])<1e-8*(1+abs(b[k])),k
        torch.testing.assert_close(torch.tensor(a["final"],dtype=torch.double),
                                   torch.tensor(b["final"],dtype=torch.double),atol=1e-11,rtol=1e-10)


@torch.no_grad()
def run(shard):
    torch.set_num_threads(1)
    enable_strict_determinism(0)
    job,side=divmod(shard,2)
    src=json.loads(Path(f"prior/eval/{job+4}.json").read_text())
    mode=("tight","wide")[side]
    split,head,j=src["split"],src["head"],src["j"]
    assert split in ("id","ood")
    models={k:m for k,m in locked().items() if k.startswith(("plain","fold"))}
    hashes=lambda:{k:sha256_tensors(m.state_dict()) for k,m in models.items()}
    before=hashes()
    assert all(src["weights"][k]==v for k,v in before.items())
    r=Replay(blocks(split)[head],torch.arange(j,j+8),mode,models)
    paths={}
    actions={}
    first={}
    matches={}
    for k in models:
        paths[k],actions[k],first[k]=r.walk(k)
        verify(paths[k],src["result"][mode][k])
        if k.startswith("fold"):
            paths[k+"_base"]=r.walk(k,head="off")[0]
            paths[k+"_noD"]=r.walk(k,head="noD")[0]
    print("locked",split,head,j,mode,flush=True)
    target=tv(r.x,first["fold0"])
    total=lambda k:r.x.new_tensor([t["total_tv"] for t in paths[k]])
    for k in ("plain0","plain1"):
        move=tv(r.x,first[k])
        assert (move>=target).all()
        alpha,low=r.first_match(actions[k],target,1.)
        beta,high=r.first_match(actions["fold0"],move,4.)
        ray=r.x+(first[k]-r.x)*(target/move)[:,None]
        assert (tv(r.x,ray)-target).abs().max()<1e-10
        paths[k+"_ray"]=r.summarize([ray])
        paths[k+"_upfold"]=r.summarize([high])
        paths[k+"_first"]=r.walk(k,alpha[:,None],first_only=True)[0]
        assert (tv(r.x,low)-target).abs().max()<1e-7
        a,err,bracket=r.full_match(k,total(k),total("fold0"))
        paths[k+"_full"]=r.walk(k,a[:,None])[0]
        residual=(total(k+"_full")-total("fold0")).abs()
        torch.testing.assert_close(err,residual,rtol=1e-6,atol=1e-10)
        assert ((a>0)&(a<=1)).all()
        matches[k]=dict(first=alpha.tolist(),reverse=beta.tolist(),full=a.tolist(),residual=residual.tolist(),
                        bracket=bracket.tolist(),initially_above=(total(k)>=total("fold0")).tolist())
        print(k,int((residual<=1e-5).sum()),flush=True)
    assert hashes()==before
    Path(f"diag/{shard}.json").write_text(json.dumps(dict(split=split,head=head,j=j,mode=mode,
        hashes=before,paths=paths,matches=matches),allow_nan=False))


if __name__=="__main__":
    run(int(sys.argv[1]))

"""P2-X4 admission from training-only E0 trajectories, before any time-loss update."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from p2_factors import (ops,OUT,X3,ARMS,SEEDS,read,save,sha,state,Frozen,head,
                       training,plan,rollout,objectives,count,check_ledger)
from p2_factors_fit import stamp, label
from p2_suffix import SCALE,DELTA,T


def census(seed):
    train,cache=training()
    repeats=Counter()
    positions={}
    for meta,g,mask in plan(seed):
        if mask is None:
            mask=torch.zeros_like(g.edge_mask)
        assert torch.equal(*mask.chunk(2))
        for j,idx in enumerate(meta["ids"]):
            ix=mask[j].nonzero().flatten().tolist()
            k=idx, ix[0] if ix else -1
            if k not in positions:
                match=(cache["occ"][:,idx]==mask[j]).all(1)
                positions[k]=int(match.nonzero()[0,0])
            repeats[k]+=1
    assert len(repeats)==252 and sum(repeats.values())==768
    keys=sorted(repeats)
    for first in range(0,len(keys),14):
        selected=keys[first:first+14]
        ids=torch.tensor([k[0] for k in selected])
        pos=torch.tensor([positions[k] for k in selected])
        occ=cache["occ"][pos,ids]
        g=ops.paired(train.slice(ids),{"Q":cache["flow"][pos,ids]})
        yield g, torch.cat((occ,occ)), [dict(graph=i,edge=j,side=s,repeats=repeats[i,j])
                                     for s in ("D","N") for i,j in selected]


def trajectory(m,net,arm,uq,g,mask,keys):
    hidden=[]
    hook=net.merge[-1].register_forward_pre_hook(lambda mod,args:hidden.append(args[0].detach()))
    try:
        with count() as ledger:
            e,p,ok,controls,_=rollout(m,net,arm,g,mask,uq)
    finally:
        hook.remove()
    check_ledger(ledger,len(keys))
    assert len(hidden)==15 and torch.equal(ok[0],~mask.any(1))
    v=objectives(e,p)
    theta=[z["theta"] for z in controls]
    assert all((z==.5).all() for z in theta)
    design=torch.cat((torch.stack(hidden),torch.ones_like(e)[...,None]),-1)
    y={}
    # At E0 all future theta depend on a zero final weight: the sole nonzero
    # parameter Jacobian is the last affine layer. Check it against actual autograd.
    for k,loss in v.items():
        grads=torch.autograd.grad(loss.sum(),[p,e,*theta,*net.parameters()],retain_graph=k!="tol")
        assert all(g.isfinite().all() for g in grads)
        assert not any(g.any() for g in grads[17:-2])
        action=torch.stack(grads[2:17])
        term=.25*design*action[...,None]
        params=term.sum(0)
        total=torch.cat((grads[-2].flatten(),grads[-1].flatten()))
        torch.testing.assert_close(params.sum(0),total,rtol=2.e-8,atol=1.e-7)
        y[k]=dict(action=action,rho=grads[0],eff=grads[1],param=params,
                  net=params.norm(dim=1),local=term.norm(dim=-1),criterion=loss.detach())
    out=[]
    for j,info in enumerate(keys):
        good=ok[:,j]
        t=good.nonzero().flatten()
        exit_at=(good[:-1]&~good[1:]).nonzero().flatten()
        rec=dict(**info,first=int(t[0]) if len(t) else None,
                 exit=int(exit_at[0])+1 if len(exit_at) else None,
                 rho=p[:,j].detach().tolist(),ok=good.tolist(),e=e[:,j].detach().tolist(),
                 gain=[a["gain"][j].item() for a in controls])
        for k,values in y.items():
            rec[k]={name:(vec[j] if name in ("net","param","criterion") else vec[:,j]).tolist()
                    for name,vec in values.items()}
        out.append(rec)
    return out


def distribution(z):
    z=np.sort(abs(np.asarray(z,dtype=float)))[::-1]
    assert np.isfinite(z).all() and z.sum()>0.
    return dict(n=len(z),top1=float(z[0]/z.sum()),top1pct=float(z[:int(np.ceil(len(z)*.01))].sum()/z.sum()),
               median=float(np.median(z)),peak=float(z[0]),ess=float(z.sum()**2/(z@z)))


def summarize(rr,k):
    out={}
    for b in ("D","N"):
        group=[v for v in rr if v["side"]==b]
        intact=[v for v in group if v["edge"]<0]
        injured=[v for v in group if v["edge"]>=0]
        lost=[v for v in injured if v["exit"]]
        previous=[(v,t) for v in lost for t in range(v["first"],v["exit"]-1)]
        acute=[(v,t) for v in injured for t in range(15) if v["first"] is None or t<v["first"]]
        def readout(samples):
            if not samples:
                return dict(n=0,up=0,down=0)
            dx=np.array([v[k]["action"][t] for v,t in samples])
            return dict(n=len(dx),up=int((dx < -1.e-12).sum()),down=int((dx > 1.e-12).sum()),
                       median=float(np.median(dx)),absolute=float(np.median(abs(dx))),
                       norm=distribution([v[k]["local"][t] for v,t in samples]) if np.any(dx) else None)
        out[b]=dict(first=readout([(v,0) for v in intact]),acute=readout(acute),
                    before=readout(previous),fall=readout([(v,v["exit"]-1) for v in lost]),
                    earlier_cases=sum(any(a>1.e-12 for a in v[k]["action"][v["first"]:v["exit"]-1]) for v in lost),
                    recovered=sum(v["first"] is not None for v in injured),lost=len(lost))
    active=[(r,j) for r in rr for j,p in enumerate(r["rho"]) if p>0.]
    out["positive"]=distribution([r[k]["rho"][j] for r,j in active])
    out["head"]=distribution([r[k]["net"] for r in rr])
    out["theta"]=distribution([x for r in rr for x in r[k]["action"]])
    out["zero_head"]=sum(r[k]["net"]<1.e-12 for r in rr)
    return out


def inspect(job):
    arm,seed=job
    torch.set_num_threads(1)
    source=stamp()
    file=OUT/f"audit_{arm}{seed}.json"
    if file.exists():
        info=read(file)
        assert info["lock"]==source and info["code"]==sha(Path(__file__))
        return file.name,sha(file)
    m,net=Frozen(seed),head(seed)
    m0,h0=state(m.state_dict()),state(net.state_dict())
    t=perf_counter()
    rec={}
    for mode in ("o","p"):
        rr=[]
        for args in census(seed):
            rr.extend(trajectory(m,net,arm,mode=="p",*args))
        assert len(rr)==504
        rec[mode]=rr
        print(mode,arm,seed,len(rr),"E0",round(perf_counter()-t,1),flush=True)
    assert state(m.state_dict())==m0 and state(net.state_dict())==h0
    assert not any(k.grad is not None for k in list(m.parameters())+list(net.parameters()))
    prior=read(X3/f"e0_{arm}{seed}.json")["records"]
    discrepancy=[]
    changed=[]
    for a,b,ref in zip(rec["o"],rec["p"],prior,strict=True):
        assert all(a[k]==b[k]==ref[k] for k in ("graph","side","edge","repeats"))
        assert all(a[k]==b[k] for k in ("first","exit"))
        assert abs(a["gain"][0]-ref["first_gain"])<1.e-8
        assert all(a[k]==b[k] for k in ("ok","rho","e"))
        for key in ("time","tol","old"):
            assert a[key]["action"]==b[key]["action"]
            if a["side"]=="D":
                assert a[key]["param"]==b[key]["param"]
        err=max(abs(x-y)/(1+abs(y)) for x,y in zip(a["old"]["action"],ref["complete"]))
        discrepancy.append(err)
        if err>1.e-4 or (a["first"],a["exit"],a["ok"][-1])!=(ref["first"],ref["exit"],ref["final"]):
            changed.append(dict(graph=a["graph"],side=a["side"],edge=a["edge"],err=err,
                prior=[ref["first"],ref["exit"],ref["final"]],local=[a["first"],a["exit"],a["ok"][-1]]))
    reports={mode:{k:summarize(z,k) for k in ("old","time","tol")} for mode,z in rec.items()}
    save(file,dict(lock=source,code=sha(Path(__file__)),reports=reports,trajectories=rec,changed=changed,
        arm=arm,seed=seed,discrepancy=max(discrepancy),seconds=perf_counter()-t,n=1008,solves=1008*16))
    print("ENVIRONMENT",arm,seed,changed,flush=True)
    return file.name,sha(file)


def certify(files):
    fit=stamp()
    result={}
    divergent=any(read(OUT/k)["changed"] for k in files)
    if divergent:
        # This is an additional comparability requirement; an eight-batch match alone is insufficient.
        assert (OUT/"matched.json").is_file(), "same-environment baseline required"
        env=read(OUT/"environment.json")
        assert env["audits"]==files and env["baseline"]==sha(OUT/"matched.json")
    for f,digest in files.items():
        assert sha(OUT/f)==digest
        info=read(OUT/f)
        assert info["lock"]==fit and info["code"]==sha(Path(__file__))
        for mode,record in info["reports"].items():
            j=record["time"]
            checks=dict(first=all(j[b]["first"]["up"]>=32 for b in ("D","N")),
                earlier=all(j[b]["earlier_cases"]>0 for b in ("D","N")),
                deficit=j["positive"]["top1pct"]<=.5,
                parameter=j["head"]["top1"]<=.5,nonzero=j["zero_head"]<504)
            key=label(mode,info["arm"],info["seed"])
            result[key]=dict(checks=checks,passed=all(checks.values()),measures=record,
                             e0_delta=info["discrepancy"])
            print(key,checks,"top",j["positive"]["top1pct"],j["head"]["top1"],
                  "up",j["D"]["first"]["up"],j["N"]["first"]["up"],flush=True)
    assert len(result)==8 and read(OUT/"power.json")["stamp"]==fit
    save(OUT/"admission.json",dict(admit=all(v["passed"] for v in result.values()),scores=result,
          fit=fit,audits=files,source=sha(OUT/"power.json"),program=sha(Path(__file__))))


if __name__=="__main__":
    if len(sys.argv)==2 and sys.argv[1]=="collect":
        with ProcessPoolExecutor(max_workers=4) as pool:
            files=dict(pool.map(inspect,[(arm,s) for s in SEEDS for arm in ARMS]))
        save(OUT/"audit_files.json",files)
    elif len(sys.argv)==2 and sys.argv[1]=="check":
        certify(read(OUT/"audit_files.json"))
    else:
        raise ValueError("collect/check")

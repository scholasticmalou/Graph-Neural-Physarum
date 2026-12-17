"""Training-only VJP attribution. No optimization or changes to delivered trajectories."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from p2_factors import OUT, read, save, sha, objectives, count, check_ledger, head, Frozen, rollout
from p2_factors_admit import census


def trace(arm,seed,target,record):
    m,net=Frozen(seed),head(seed)
    def key(v):
        return v["graph"],v["edge"],v["side"]
    for g,mask,keys in census(seed):
        if key(target) not in map(key,keys):
            continue
        i=list(map(key,keys)).index(key(target))
        with count() as cost:
            e,p,ok,controls,_=rollout(m,net,arm,g,mask,True)
        check_ledger(cost,len(keys))
        np.testing.assert_allclose(p[:,i].detach().numpy(),target["rho"],rtol=1.e-12,atol=1.e-11)
        assert ok[:,i].tolist()==target["ok"]
        theta=[c["theta"] for c in controls]
        j=int(np.argmax(abs(np.asarray(target["time"]["action"]))))
        val=objectives(e,p)
        def grad(z):
            return float(torch.autograd.grad(z,theta[j],retain_graph=True)[0][i])
        per=[]
        for step in range(15):
            dq=grad(p[step,i]) if step>=j else 0.
            de=grad(e[step,i]) if step>=j else 0.
            parts=dict(step=step+1,deficit=target["rho"][step],log_power=target["e"][step],
                       drho=dq,dlogp=de)
            for rule in ("old","time","tol"):
                parts[rule+"_service"]=dq*target[rule]["rho"][step]
                parts[rule+"_energy"]=de*target[rule]["eff"][step]
                parts[rule+"_slope"]=target[rule]["rho"][step]
            per.append(parts)
        check={}
        for rule in ("old","time","tol"):
            sum_service=sum(v[rule+"_service"] for v in per)
            sum_energy=sum(v[rule+"_energy"] for v in per)
            joint=grad(val[rule][i])
            np.testing.assert_allclose(joint,sum_service+sum_energy,atol=1.e-6,rtol=1.e-7)
            np.testing.assert_allclose(joint,target[rule]["action"][j],atol=1.e-6,rtol=1.e-7)
            check[rule]=dict(actual=joint,service=sum_service,energy=sum_energy,
                             max_step=max(per,key=lambda v:abs(v[rule+"_service"]))["step"])
        # Tiny perturbations check the derivative; a 1% acceptance displacement
        # measures the realized finite response, not a candidate policy.
        def perturb(step):
            pos=[]
            def override(mod,args,theta0):
                t=len(pos)
                pos.append(t)
                if t!=j:
                    return theta0
                x=theta0.clone()
                x[i]+=step
                return x
            hook=net.register_forward_hook(override)
            try:
                with torch.no_grad(),count() as c:
                    en,pen,valid,_,_=rollout(m,net,arm,g,mask,True)
                    v=objectives(en,pen)
                check_ledger(c,len(keys))
                assert len(pos)==15
                return dict(direction=step,cost=c,loss=v["time"][i].item(),
                            service=valid[:,i].tolist(),rho=pen[:,i].tolist())
            finally:
                hook.remove()
        fd=[]
        for size in (1.e-8,1.e-6,.01):
            before,after=perturb(-size),perturb(size)
            fd.append(dict(size=size,negative=before,positive=after,
                      slope=(after["loss"]-before["loss"])/(2*size)))
        print(arm,seed,key(target),j,"steps",check["time"],"fd",[v["slope"] for v in fd],flush=True)
        return dict(arm=arm,seed=seed,key=key(target),first=target["first"],exit=target["exit"],
              index=j,trace=per,check=check,fd=fd,anchor=cost,record=record)
    raise AssertionError("missing census record")


if __name__=="__main__":
    torch.set_num_threads(1)
    source=read(OUT/"audit_files.json")
    out=[]
    for f,h in source.items():
        assert sha(OUT/f)==h
        a=read(OUT/f)
        rows=a["trajectories"]["p"]
        idx=max(range(len(rows)),key=lambda i:rows[i]["time"]["net"])
        out.append(trace(a["arm"],a["seed"],rows[idx],idx))
    save(OUT/"jacobian.json",dict(code=sha(Path(__file__)),source=source,records=out))

"""Offline CPU/CUDA cross-check. Torch VJPs of outcome scores, not parameter gradients."""
from pathlib import Path
import sys
import numpy as np
import torch
from p2_suffix import (ROOT, X3, DELTA, EPS, T, SCALE, TOL, SIGN, EVENTS, SCHEMES,
                       read, rows, sha, write, table, lock, reject, packet)
from p2_suffix_rank import data
from p2_suffix_timing import ETA, onset, FORMS


def torch_scores(r,e):
    # Independent, stable suffix reduction, also finite for float32 exponent ranges.
    suffixes=[]
    for i in range(T):
        v=r[:,i:]/EPS
        m=v.amax(1,keepdim=True)
        scaled=torch.exp(-m[:,0])+((v-m).exp()*(-torch.expm1(-v))).sum(1)
        suffixes.append(EPS*(m[:,0]+scaled.log()))
    s=torch.stack(suffixes,1)
    h=r.flip(1).cummax(1).values.flip(1)
    def basic(pressure,w):
        return (SCALE*pressure+e.relu()-(-e).relu()*w).mean(1)
    g=torch.exp(-s/DELTA)
    hard=(h==0.).to(r)
    a=torch.exp(-h/DELTA)
    result=dict(old=basic(r,1.), max=basic(h,1.), smooth=basic(s,1.),
        gate_only=basic(r,a),max_gate=basic(h,a),smooth_gate=basic(s,g),
        limit=basic(h,hard),smooth_limit=basic(s,hard),
        soft_count=(1.-g).sum(1),bad_suffix_count=(1.-hard).sum(1))
    n=torch.arange(T,0,-1,dtype=r.dtype,device=r.device)
    efficiency=(e.flip(1).cumsum(1).flip(1)/n).sigmoid()
    severity=r.mean(1)
    miss=T+severity/(1.+severity)
    L=torch.cat([T-n+efficiency,miss[:,None]],1)
    for k,gate in zip(FORMS,(hard,g,1./(1.+s/ETA)),strict=True):
        result[k]=miss-(gate*L.diff(dim=1)).sum(1)
    return result


def energy_slot(q,G,qs,qf,gs,gf,mask,fixed):
    if (fixed.sum(1)<1).any() or (~mask.any(1)).any():
        raise ValueError("no control or no edge")
    if not all((z[mask]>0.).all() for z in (G,gs,gf)):
        raise ValueError("invalid physical edge")
    def point(Q,g):
        value=torch.where((fixed.sum(1)==1)[:,None],q,Q)
        return ((value.masked_fill(~mask,0.)**2)/g.masked_fill(~mask,1.)).sum(1)
    s,f=point(qs,gs),point(qf,gf)
    return 2*(s-f)/torch.where(s+f>0,s+f,1.)


def finite_device(device):
    tensor=lambda v:torch.as_tensor(v,dtype=torch.double,device=device)
    q=tensor([[1.,0.,2.,0.]]).expand(3,-1).clone()
    G=tensor([[1.,2.,.7,0.]]).expand(3,-1).clone()
    gs=G*.9
    gf=G*1.1
    mask=G>0
    fixed=tensor([[1,0,0,0],[1,1,1,1],[1,0,0,1]]).bool()
    reject(lambda:energy_slot(q,G,q,q,gs,gf,mask,~torch.ones_like(fixed)))
    reject(lambda:energy_slot(q,G,q,q,-gs,gf,mask,fixed))
    assert not energy_slot(q,G,q,q,G,G,mask,fixed).any()
    assert not energy_slot(q*0,G,q*0,q*0,G,G,mask,fixed).any()
    def field(a):
        return energy_slot(q,G,.9*q,1.1*q,gs,gf*a,mask,fixed)
    alpha=tensor(1.).requires_grad_(True)
    val=field(alpha)
    assert val[0]>0 and val[1]<0 and val[1]==val[2] and val.isfinite().all()
    torch.testing.assert_close(energy_slot(-q,G,-.9*q,-1.1*q,gs,gf,mask,
              fixed.roll(1,dims=1)),val)
    slope=torch.autograd.grad(val.sum(),alpha)[0]
    proxy=(field(1.+1.e-6)-field(1.-1.e-6)).sum()/2.e-6
    torch.testing.assert_close(slope,proxy,rtol=1.e-6,atol=1.e-8)
    checks={"power":float(abs(slope-proxy))}
    r=tensor(np.stack([np.geomspace(.05,2.e-5,T),np.full(T,1.e-4)]))
    e=tensor(np.tile(np.linspace(-.42,.13,T),(2,1)))
    for key in ("smooth_gate","exp_time","tol_time"):
        controls=(r.clone().requires_grad_(),e.clone().requires_grad_())
        grads=torch.autograd.grad(torch_scores(*controls)[key].sum(),controls)
        for i,tag in enumerate(("rho","energy")):
            def at(a):
                return torch_scores(r*(1.+(a if i==0 else 0.)),e+(a if i==1 else 0.))[key].sum()
            ad=(grads[i]*(r if i==0 else 1.)).sum()
            fd=(at(1.e-5)-at(-1.e-5))/2.e-5
            torch.testing.assert_close(ad,fd,rtol=1.e-6,atol=2.e-8)
            assert ad.abs()>1.e-9
            checks[key+"_"+tag]=float((ad-fd).abs())
    for dtype in (torch.float32,torch.float64):
        rr=tensor(np.vstack((np.full(T,np.log(2)),np.zeros(T),np.eye(T)*.02))).to(dtype).requires_grad_()
        scores=torch_scores(rr,rr*0)
        grad=torch.autograd.grad(sum(v.sum() for v in scores.values()),rr)[0]
        assert grad.isfinite().all() and all(v.isfinite().all() for v in scores.values())
    return checks


def independent(ra,ea,rb,eb,soft):
    def suffix(r):
        # Python summation is deliberately independent of the production reverse cumsum.
        if not soft:
            return np.array([max(r[k:]) for k in range(T)])
        return np.array([EPS*np.log1p(sum(np.expm1(r[k:]/EPS))) for k in range(T)])
    a,b=suffix(ra),suffix(rb)
    def score(e,v,t):
        return np.mean(SCALE*v+np.where(e>0,e,np.where(v<=t,e,0.)))
    contrast=[score(eb,b,t)-score(ea,a,t) for t in set([0.,*a,*b])]
    return min(contrast),max(contrast)


def concentration(v):
    z=np.sort(v)[::-1]
    assert np.isfinite(z).all() and z.sum()>0
    def portion(k):
        return float(z[:k].sum()/z.sum())
    return dict(n=len(z),median=float(np.median(z)),p95=float(np.quantile(z,.95)),peak=float(z[0]),
            top1=portion(1),top01pct=portion(int(np.ceil(len(z)*.001))),top1pct=portion(int(np.ceil(len(z)*.01))),
            ess=float(z.sum()**2/(z@z)),above100=int((z>100*SCALE/T).sum()),
            below001=int((z<.01*SCALE/T).sum()))


def run(dest,devices):
    first=lock()
    rank,work,timing=[dest.parent/n for n in ("rank","work","timing")]
    prior = {}
    for directory,item in ((rank,"rank.json"),(work,"work.json"),(timing,"timing.json")):
        obj=read(directory/item)
        assert all(sha(directory/k)==v for k,v in obj["files"].items())
        prior[item]=sha(directory/item)
    verify={dev:finite_device(dev) for dev in devices}
    frozen=data()
    records={(*idx,a):r for idx,block in frozen.items() for a,r in block.items()}
    keys=list(records)
    ix={k:i for i,k in enumerate(keys)}
    r,e=[np.stack([getattr(records[v],k) for v in keys]) for k in ("rho","energy")]
    scores={k:np.array([records[v].values[k] for v in keys]) for k in SCHEMES}
    derivatives={}
    for k in FORMS:
        val,rg,eg=onset(r,e,k)
        scores[k]=val
        if rg is not None:
            derivatives[k]=(rg,eg)
    feat={}
    for dev in devices:
        tr,te=[torch.tensor(x,dtype=torch.float64,device=dev,requires_grad=True) for x in (r,e)]
        vals=torch_scores(tr,te)
        for k,v in vals.items():
            diff=np.abs(v.detach().cpu().numpy()-scores[k])
            verify[dev][k+"_score"]=float(diff.max())
            assert diff.max()<2.e-9
        for k in ("old","smooth_gate","exp_time","tol_time"):
            grads=torch.autograd.grad(vals[k].sum(),(tr,te),retain_graph=True)
            assert all(g.isfinite().all() and (g>=-1.e-9).all() for g in grads)
            if k in derivatives:
                for ref,g,tag in zip(derivatives[k],grads,("rho","energy"),strict=True):
                    diff=np.abs(ref-g.cpu().numpy())/(1.+np.abs(ref))
                    assert diff.max()<1.e-7
                    verify[dev][k+"_"+tag+"_scaled"]=float(diff.max())
            if dev==devices[0]:
                for arm in ("all","primary","sq0","h","sql","hl"):
                    idx=[k0[0] in EVENTS and (arm=="all" or (arm=="primary" and k0[-1] in ("h","hl","sq0","sql"))
                         or arm==k0[-1]) for k0 in keys]
                    active=r[idx]>0
                    mag=grads[0].cpu().numpy()[idx]
                    feat[k+"/"+arm]=concentration(mag[active])
        print(dev,verify[dev])
    # Reconstruct the exact delivery time independently, including never-served outcomes.
    comp=[]
    for k,y in records.items():
        ok=y.rho==0
        last_ok=T+1
        for t in range(T):
            if ok[t:].all():
                last_ok=t+1
                break
        assert last_ok==max(y.stay,1)
        exact=(T+y.rho.mean()/(1+y.rho.mean()) if last_ok>T else
               last_ok-1+1/(1+np.exp(-y.energy[last_ok-1:].mean())))
        assert abs(exact-scores["hard_time"][ix[k]])<1.e-12
    bound_error=0.
    for row in rows(rank/"losses.csv"):
        tag=(row["split"],row["side"],int(row["seed"]),int(row["index"]),row["graph"])
        l,h=ix[(*tag,row["ref"])],ix[(*tag,row["learn"])]
        for soft,mode in enumerate(("max","smooth")):
            lo,hi=independent(r[l],e[l],r[h],e[h],soft)
            bound_error=max(bound_error,abs(lo-float(row[mode+"_low"])),abs(hi-float(row[mode+"_high"])))
        if row["part"]=="event":
            comp.append(dict(**row,**{k:scores[k][h]-scores[k][l] for k in FORMS}))
    assert len(comp)==104 and bound_error<1.e-10
    outliers=[]
    st=read(timing/"timing.json")["groups"]
    for row in rows(rank/"stress.csv"):
        if row["part"]!="event":
            continue
        tag=(row["split"],row["side"],int(row["seed"]),int(row["index"]),row["graph"])
        l,h=ix[(*tag,row["prefer"])],ix[(*tag,row["other"])]
        if scores["tol_time"][h]-scores["tol_time"][l]<=SIGN:
            outliers.append(dict(**row,**{k:scores[k][h]-scores[k][l] for k in FORMS},
                            tau_a=records[keys[l]].first,tau_b=records[keys[h]].first,
                            stay_a=records[keys[l]].stay,stay_b=records[keys[h]].stay))
    assert len(outliers)==sum(st["stress/"+case+"/event"]["tol_time"]["n"]-
            st["stress/"+case+"/event"]["tol_time"]["win"] for case in ("relapse","never","deep"))
    dest.mkdir(exist_ok=False)
    table(dest/"challenges.csv",comp)
    table(dest/"counterexamples.csv",outliers)
    write(dest/"audit.json",dict(sources=first,prior=prior,torch=str(torch.__version__),
          device=torch.cuda.get_device_name(0) if "cuda" in devices else "cpu",
          gates=verify,paths=len(records),sensitivity=feat,envelope_check=bound_error,
          files={p.name:sha(p) for p in dest.glob("*.csv")},code=sha(Path(__file__))))
    print("VERIFIED",len(records),len(comp),len(outliers),feat["tol_time/primary"])


if __name__=="__main__":
    torch.set_num_threads(1)
    run(Path(sys.argv[1]),sys.argv[2:] or ["cpu","cuda"])

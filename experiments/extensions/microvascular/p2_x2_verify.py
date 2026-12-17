"""Independent NumPy reconstruction of all five operators from pre-action fields only."""
import json
from pathlib import Path
import sys
import numpy as np

from p2_x_verify import nominal,sha
from p2_x2_stats import ROOT,DEST,PREV,NEW,manifest,table

GEOM=Path(sys.argv[4])/"geometry.npz"


def sig(v):
    return np.exp(-np.logaddexp(-v,0))


def reallocate(b,score,theta,soft):
    m=b.sum(1,keepdims=True)
    required=theta[:,None]*m
    if not soft:
        ret=np.zeros_like(b)
        for t,(w,z) in enumerate(zip(b,score,strict=True)):
            if required[t,0]==0:
                continue
            if theta[t]==1:
                ret[t]=w
                continue
            order=np.argsort(-z)
            s=w[order].cumsum()
            cutoff=z[order[min(int(np.searchsorted(s,required[t,0])),len(s)-1)]]
            equal=abs(z-cutoff)<=1.e-12*(1+abs(cutoff))
            priority=(z>cutoff)&~equal
            ret[t,priority]=w[priority]
            if w[equal].sum()>0:
                ret[t,equal]=w[equal]*np.clip((required[t,0]-w[priority].sum())/w[equal].sum(),0,1)
        return ret
    den=np.where(m>0,m,1.)
    center=(b*score).sum(1,keepdims=True)/den
    c=np.where(b>0,score-center,0.)
    t=.1*np.sqrt((b*c*c).sum(1,keepdims=True)/den+1.e-16)
    value=c/t
    flip=theta[:,None]>.5
    v=np.where(flip,-value,value)
    count=np.minimum(1.-theta,theta)[:,None]*m
    lower=v.min(1,keepdims=True)-800.
    upper=v.max(1,keepdims=True)+800.
    for _ in range(84):
        l=(lower+upper)*.5
        too_much=(b*sig(v-l)).sum(1,keepdims=True)>count
        lower=np.where(too_much,l,lower)
        upper=np.where(too_much,upper,l)
    p=sig(v-l)
    return b*np.where(flip,1-p,p)


def check(A,fixed,lo,cap,floor,x,p,q,G,s,f,arm):
    free=np.delete(A,fixed,axis=0)
    K=(free[None]*G[:,None,:])@free.T
    inv=np.eye(len(free))[None]/np.diagonal(K,axis1=1,axis2=2)[:,:,None]
    B=inv-.25*inv@K@inv
    R=np.eye(len(lo))[None]-(G[:,:,None]*free.T[None])@B@free
    T=nominal(x,lo)
    def pulse(z):
        return (nominal(z,lo)/T-1.)*G*(p@A)
    u,v=pulse(s),pulse(f)
    qs=q+(R@u[...,None])[...,0]
    qf=q+(R@v[...,None])[...,0]
    scale=np.maximum(floor,.1)
    margins=np.stack([np.where(cap,(abs(j)-floor)/scale,np.inf) for j in (q,qs,qf)],axis=1)
    x0,ms,mf=margins.min(2).T
    theta=1.-sig((.02-np.minimum(x0,mf))/.02)*sig((ms-mf)/.02)
    if arm=="rq":
        theta[:]=.5
    ub=np.sort(margins,axis=2)[:,:,min(1,len(cap)-1)]
    z=margins.min(1)
    selected=cap&((z<0)|(margins<=ub[...,None]+1.e-12).any(1))
    value=-z/.02
    # Equivalent stable log(softplus) without exponentiating a large positive logit.
    logw=np.where(value < -32.,value,np.log(np.logaddexp(value.clip(min=-32.),0.)))
    logw=np.where(selected,logw,-np.inf)
    w=np.exp(logw-logw.max(1,keepdims=True))
    w/=w.sum(1,keepdims=True)
    neff=1/(w*w).sum(1)
    if arm=="ha":
        return s+theta[:,None]*(f-s),theta,neff,selected,None
    if arm=="ra":
        w=(margins[:,2]<=mf[:,None]+1.e-12).astype(float)
        w/=w.sum(1,keepdims=True)
    den=abs(qs)+abs(qf)
    sec=np.divide(qs+qf,den,out=np.zeros_like(qf),where=den>0)
    l=w*sec/scale
    credit=(l[:,None,:]@R)[:,0,:]*(v-u)
    d=f-s
    per=np.divide(credit,abs(d),out=np.zeros_like(d),where=d!=0.)
    plus=reallocate(d.clip(min=0),per,theta,arm=="soft")
    minus=reallocate((-d).clip(min=0),per,theta,arm=="soft")
    y=s+plus-minus
    return y,theta,neff,selected,credit


def verify():
    meta,prev=manifest()
    with np.load(GEOM) as data:
        geom=dict(data)
    errors={op:dict(states=0,mass=0.,theta=0.,neff=0.,credit=0.) for op in NEW}
    for name,h in meta["files"].items():
        src=ROOT/"runs"/name
        assert sha(src)==h
        with np.load(src) as pack:
            info=json.loads(str(pack["meta"]))
            split=info["split"]
            bare=split.removeprefix("event_")
            event=bare!=split
            for side,fixed in (("D",[0,1,2,3]),("N",[0]),("M",[0,3])):
                if event and side!="D":
                    continue
                valid=pack[side+"_valid"]
                cap=pack[side+"_ha_tgt"]
                for op in NEW:
                    pre=side+"_"+op+"_"
                    x,p,q,G,s,f,theta,neff,members=[pack[pre+k] for k in
                        ("x","P","Q","G","source","full","theta","neff","members")]
                    if op!="ha":
                        rec=pack[pre+"credit"]
                    for j,key in enumerate(info["keys"]):
                        i=meta["setup"][split]["events"][j]["graph_idx"] if event else j
                        assert prev["setup"][bare]["keys"][i]==key
                        n=int(geom[bare+"_nodes"][i].sum())
                        em=valid[j]
                        u,v=geom[bare+"_edges"][i][:,em]
                        A=(np.eye(n)[u]-np.eye(n)[v]).T
                        y,t,eff,chosen,c=check(A,fixed,geom[bare+"_lo"][i,em],cap[j,em],
                           geom[bare+"_qmin"][i,em],x[:-1,j,em],p[:-1,j,:n],q[:-1,j,em],G[:-1,j,em],
                           s[:,j,em],f[:,j,em],op)
                        np.testing.assert_array_equal(chosen,members[:,j,em])
                        e=errors[op]
                        e["states"]+=len(t)
                        for k,diff in (("mass",y-x[1:,j,em]),("theta",t-theta[:,j]),("neff",eff-neff[:,j])):
                            e[k]=max(e[k],float(abs(diff).max()))
                        if c is not None:
                            e["credit"]=max(e["credit"],float(abs(c-rec[:,j,em]).max()))
    print(errors)
    for e in errors.values():
        assert e["states"]==16260 and e["mass"]<1.e-9 and e["theta"]<1.e-10 and e["neff"]<1.e-8 and e["credit"]<1.e-8
    with (DEST/"verify.json").open("x",encoding="utf8") as h:
        json.dump(dict(result=errors,code=sha(Path(__file__)),physics=sha(Path(__file__).with_name("p2_x_verify.py")),
                       source=sha(ROOT/"finished.json"),geometry=sha(GEOM)),h,indent=1,allow_nan=False)


if __name__=="__main__":
    verify()

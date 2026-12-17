"""NumPy check: reconstruct the entire R decision using no candidate outcomes or masks."""
import json
import hashlib
from pathlib import Path
import sys
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def nominal(x,lo):
    # Fixed synthetic hematocrit 0.40. The length and unit factors cancel in each ratio.
    diameter=3.5*np.sqrt(x/lo)*(92./55.)**(1/3)
    ratio=1/(1+1.e-11*diameter**12)
    a=(.8+np.exp(-.075*diameter))*(ratio-1.)+ratio
    h=np.expm1(a*np.log(.60))/np.expm1(a*np.log(.55))
    eta=6*np.exp(-.085*diameter)+3.2-2.44*np.exp(-.06*diameter**.645)
    f=(diameter/(diameter-1.1))**2
    mu=(1+(eta-1)*h*f)*f
    return x*x/mu


def take(cap,b):
    total=.5*cap.sum()
    if total==0:
        return cap
    order=np.argsort(-b)
    pos=np.searchsorted(cap[order].cumsum(),total)
    cut=b[order[pos]]
    tol=1.e-12*(1+abs(cut))
    free=abs(b-cut)<=tol
    ret=np.where(b>cut+tol,cap,0.)
    assert cap[free].sum()>0
    ret[free]=cap[free]*np.clip((total-ret.sum())/cap[free].sum(),0.,1.)
    return ret


def replay(A,fixed,lo,cap,mins,x,p,q,G,s,f):
    """Dense matrix formula is for independent verification only; no inversion or future state."""
    free=np.delete(A,fixed,axis=0)
    K=(free[None]*G[:,None,:])@free.T
    inv=np.eye(len(free))[None]/np.diagonal(K,axis1=1,axis2=2)[:,:,None]
    B=inv-.25*inv@K@inv
    R=np.eye(len(lo))[None]-(G[:,:,None]*free.T[None])@B@free
    T=nominal(x,lo)
    def adjust(z):
        pulse=(nominal(z,lo)/T-1.)*G*(p@A)
        return q+(R@pulse[...,None])[...,0],pulse
    qs,us=adjust(s)
    qf,uf=adjust(f)
    scale=np.maximum(mins,.1)
    margin=np.where(cap,(abs(qf)-mins)/scale,np.inf)
    worst=margin<=margin.min(1,keepdims=True)+1.e-12
    den=abs(qf)+abs(qs)
    slope=np.divide(qf+qs,den,out=np.zeros_like(qf),where=den>0)
    weights=worst*slope/worst.sum(1,keepdims=True)/scale
    value=(weights[:,None,:]@R)[:,0,:]*(uf-us)
    d=f-s
    rank=np.divide(value,abs(d),out=np.zeros_like(d),where=d!=0)
    y=np.stack([s[t]+take(d[t].clip(min=0),rank[t])-take((-d[t]).clip(min=0),rank[t]) for t in range(len(s))])
    return worst,value,y


def main(root,prior,dest):
    with np.load(prior/"geometry.npz") as data:
        geo=dict(data)
    info=json.loads((root/"finished.json").read_bytes())
    old=json.loads((prior/"synthetic.json").read_bytes())
    assert sha(prior/"synthetic.json")=="d1c31c25fdd571ccb2c89940fd1a606572399ff9f1fcb2b9c42a3882060405e6"
    max_change=max_credit=0.
    states=0
    for name,h in info["files"].items():
        file=root/"runs"/name
        assert sha(file)==h
        with np.load(file) as z:
            meta=json.loads(str(z["meta"]))
            split=meta["split"]
            raw=split.removeprefix("event_")
            ev=split!=raw
            assert meta["keys"]==old["setup"][split]["keys"]
            for side,fixed in (("D",[0,1,2,3]),("N",[0]),("M",[0,3])):
                if ev and side!="D":
                    continue
                pre=side+"_sparse_"
                x,p,q,G,s,f,tgt,credit=[z[pre+k] for k in ("x","P","Q","G","source","full","target","credit")]
                cap=z[side+"_tgt"]
                valid=z[side+"_valid"]
                for j,graph in enumerate(meta["keys"]):
                    idx=info["setup"][split]["events"][j]["graph_idx"] if ev else j
                    assert old["setup"][raw]["keys"][idx]==graph
                    em=valid[j]
                    lo=geo[raw+"_lo"][idx,em]
                    assert len(lo)==int((geo[raw+"_dist"][idx]>=0).sum())
                    u,v=geo[raw+"_edges"][idx][:,em]
                    n=int(geo[raw+"_nodes"][idx].sum())
                    A=(np.eye(n)[u]-np.eye(n)[v]).T
                    expected,c,y=replay(A,fixed,lo,cap[j,em],geo[raw+"_qmin"][idx,em],
                        x[:-1,j,em],p[:-1,j,:n],q[:-1,j,em],G[:-1,j,em],s[:,j,em],f[:,j,em])
                    np.testing.assert_array_equal(expected,tgt[:,j,em])
                    max_change=max(max_change,float(abs(y-x[1:,j,em]).max()))
                    max_credit=max(max_credit,float(abs(c-credit[:,j,em]).max()))
                    states+=len(y)
    print("OFFLINE RECONSTRUCTION",states,max_change,max_credit)
    assert states==16260 and max_change<1.e-10 and max_credit<1.e-9
    save=dict(states=states,max_change=max_change,max_credit=max_credit,
              code=sha(Path(__file__)),geometry=sha(prior/"geometry.npz"),adjoints=0,linear_solves=0,
              source=sha(root/"finished.json"))
    with dest.open("x",encoding="utf8") as f:
        json.dump(save,f,allow_nan=False,indent=1)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

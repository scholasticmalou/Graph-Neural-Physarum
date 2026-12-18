"""Fixed T14 ranking counterfactuals. Never substitute archive scores into training."""
import json
import numpy as np
from .c5_depth_report import old,out,panel,score


def study(seed,rows):
    data = np.load(panel)
    sel = data["stage"]==0
    ok = data["feasible"]
    h = data["h"]
    path = np.load(old/f"B_net_{seed}_1.npy")[sel]
    x,y = path[:,-2:].transpose(1,0,2)
    hist = score(h,path[:,:-1])
    prior = np.where(hist[:,:,2]<=1e-8,hist[:,:,0],-np.inf).max(1)
    a,b = np.load(out/f"trace{seed}.npz")["signals"][sel,:2].transpose(1,0,2)
    u = (2**1.5-1)/h.diagonal(axis1=1,axis2=2)[:,:50]
    f = h[:,:50]*u[:,:,None]
    f[:,np.arange(50),np.arange(50)] = 0
    def mv(v):
        return np.einsum("bij,bj->bi",f,v)
    m = x[:,:50]-u-mv(x)
    cap = np.c_[m.clip(0),x[:,50:]]
    def raw(v):
        return v*np.c_[(m+mv(v*cap)).clip(0),x[:,50:]]
    def limit(r,budget):
        return r*np.minimum(1,budget/np.maximum(1e-15,r.sum(1)))[:,None]
    move = x-y
    np.testing.assert_allclose(move,limit(raw(a),10.),rtol=0,atol=1e-11)
    live = raw(np.ones_like(a))>1e-12
    known = np.zeros(len(x),bool)
    known[[r["case"] for r in rows if r["seed"]==seed and r.get("replayed")]]=True
    output = {}
    for name,price in (("sort",-b),("reverse",b),("open",None)):
        v = a.copy()
        if price is None:
            v[b<0] = 1
        else:
            for i in range(len(a)):
                idx = np.flatnonzero(live[i])
                order = idx[np.argsort(price[i,idx],kind="stable")]
                v[i,order] = np.sort(a[i,idx])
        alt = limit(raw(v),10.)
        for equal in (False,True):
            budget = np.minimum(alt.sum(1),move.sum(1)) if equal else 10.
            left,right = limit(move,budget),limit(alt,budget)
            if equal:
                np.testing.assert_allclose(left.sum(1),right.sum(1),atol=1e-10)
            metrics = score(h,np.stack((x-left,x-right),1))
            reached = metrics[:,:,2]<=1e-8
            early = hist[:,-1,2]<=1e-8
            best = np.maximum(prior[:,None],np.where(reached,metrics[:,:,0],-np.inf))
            before,after = reached.T
            output[name+str(int(equal))] = dict(
                old=int(before[ok].sum()),new=int(after[ok].sum()),
                rescued=int((~before&after&ok).sum()),lost=int((before&~after&ok).sum()),
                known=int((known&after).sum()),rate=float(np.diff(metrics[:,:,0],axis=1).mean()),
                delta_move=float((right-left).sum(1).mean()),
                unserved_rate=float(np.diff(metrics[ok&~early,:,0],axis=1).mean()),
                q3=(best[ok]>=3).sum(0).tolist(),q325=(best[ok]>=3.25).sum(0).tolist())
    return output


if __name__=="__main__":
    rows = json.loads((out/"last.json").read_text())
    (out/"order.json").write_text(json.dumps([study(i,rows) for i in (0,1)],indent=2))

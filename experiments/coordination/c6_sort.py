"""T14 fixed-state prioritization before C6 training."""
import json
import numpy as np
from .c5_depth_report import panel,old,out,score


def run(seed):
    data=np.load(panel)
    sel=data['stage']==0
    h,ok=data['h'],data['feasible']
    path=np.load(old/f'B_net_{seed}_1.npy')[sel]
    a,b=np.load(out/f'trace{seed}.npz')['signals'][sel,:2].transpose(1,0,2)
    x,y=path[:,-2:].transpose(1,0,2)
    prior=score(h,path[:,:-1])
    best=np.where(prior[:,:,2]<=1e-8,prior[:,:,0],-np.inf).max(1)
    g=h.copy()
    g[:,np.arange(100),np.arange(100)]=0
    direct=h.diagonal(axis1=1,axis2=2)
    def mv(t):
        return np.einsum('bij,bj->bi',g,t)
    i=1+mv(x)
    u=(2**1.5-1)/direct[:,:50]
    m=x[:,:50]-u*i[:,:50]
    cap=np.c_[m.clip(0),x[:,50:]]
    def raw(v):
        return v*np.c_[(m+u*mv(v*cap)[:,:50]).clip(0),x[:,50:]]
    room=raw(np.ones_like(a))
    cost=direct/(i+direct*x)
    def scale(r,z):
        return r*np.minimum(1,z/np.maximum(r.sum(1),1e-30))[:,None]
    np.testing.assert_allclose(x-y,scale(raw(a),10),atol=1e-11,rtol=0)
    res={}
    for key,q in [('price',-b),('available',-b*room),('ratio',-b*room/(1+cost*room))]:
        v=a.copy()
        for j in range(len(v)):
            idx=np.flatnonzero(room[j]>1e-12)
            v[j,idx[np.argsort(q[j,idx],kind='stable')]]=np.sort(a[j,idx])
        d=scale(raw(v),10)
        for matched in (0,1):
            budget=np.minimum((x-y).sum(1),d.sum(1)) if matched else 10
            s=score(h,np.stack([x-scale(x-y,budget),x-scale(d,budget)],1))
            passed=s[:,:,2]<=1e-8
            value=np.maximum(best[:,None],np.where(passed,s[:,:,0],-np.inf))
            res[key+str(matched)]=[passed[ok].sum(0).tolist(),(value[ok]>=3).sum(0).tolist(),
                                    float((s[:,1,0]-s[:,0,0]).mean())]
    return res


if __name__=='__main__':
    dst=out.parent/'genfp_c6_20261218'
    dst.mkdir(exist_ok=True)
    result=[run(i) for i in range(2)]
    (dst/'sort.json').write_text(json.dumps(result,indent=2))
    print(result)

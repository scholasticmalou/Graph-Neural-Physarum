"""Counterfactual controls common to the C4-F resource domains."""
import numpy as np
import torch


def align(x, y):
    """Both inputs are [arm, batch, resource]. Return actual states and scales."""
    delta = y-x
    length = delta.abs().sum(-1, keepdim=True)
    common = length.amin(0, keepdim=True)
    scale = common / torch.where(length>0, length, 1.)
    return x+scale*delta, scale


def pack(x, cost, gap, tol, epsilon):
    """x: arm,batch,time,resource. Gap is a raw nonnegative vector."""
    assert np.isfinite(x).all() and np.isfinite(cost).all() and np.isfinite(gap).all()
    assert x.shape[:3]==gap.shape[:3]==cost.shape
    length = np.abs(np.diff(x,axis=2)).sum(-1)
    np.testing.assert_allclose(length[0],length[1],rtol=0,atol=1e-9)
    np.testing.assert_array_equal(x[0,:,0],x[1,:,0])
    violation = gap>tol
    ok = ~violation.any(-1)
    # The winner must improve efficiency without pushing even one object across the line.
    harmful = ((gap-gap[::-1]>tol)|(violation&~violation[::-1])).any(-1)
    efficient = cost+epsilon[None,:,None]<cost[::-1]
    dom = efficient & ~harmful
    assert not (dom[0]&dom[1]).any()
    return dict(length=length,cost=cost,ok=ok,bad=violation.sum(-1),worst=gap.max(-1),
                harm=harmful,efficient=efficient,dom=dom,
                contrast=np.abs(x[1]-x[0]).sum(-1),
                start_gap=gap[:,:,1],end_gap=gap[:,:,-1],first=x[:,:,1],last=x[:,:,-1],
                tol=np.asarray(tol),eps=epsilon)


def report(z):
    cost, ok, dom = z["cost"], z["ok"], z["dom"]
    for i in range(cost.shape[1]):
        d = dom[:,i,1]
        early = 0 if d[0] else 1 if d[1] else -1
        winner, other = max(early,0), 1-max(early,0)
        paired = ok[:,i,-1].all()
        rec = dict(row=i,early=early,tie=int(not z["efficient"][:,i,1].any()),
                   initial=int(ok[0,i,0]),common=int(paired),first_distance=z["contrast"][i,1],
                   terminal_distance=z["contrast"][i,-1],volume=z["length"][0,i].sum(),
                   reverse=int(early>=0 and dom[other,i,-1]),
                   lost=int(early>=0 and not ok[winner,i,-1] and ok[other,i,-1]),
                   gained=int(early>=0 and ok[winner,i,-1] and not ok[other,i,-1]),
                   cost_flip=int(early>=0 and paired and z["efficient"][other,i,-1]),
                   cost_held=int(early>=0 and paired and z["efficient"][winner,i,-1]))
        for k in (0,1):
            service = ok[k,i]
            rec.update({f"cost{k}":cost[k,i,-1],f"now{k}":cost[k,i,1],
                        f"last{k}":int(service[-1]),f"reached{k}":int(service.any()),
                        f"lost_after{k}":int((service[:-1]&~service[1:]).any()),
                        f"first{k}":int(service.argmax()) if service.any() else -1,
                        f"worst{k}":z["worst"][k,i,-1],f"count{k}":z["bad"][k,i,-1]})
        yield rec

"""Offline one-step witnesses for archived H1 T14 failures, not a deployed policy."""
import json
import numpy as np
from scipy.optimize import linprog
from .c5_depth_report import panel, old, out
from .wireless_external import score


def examine(h,x,signals,truth):
    a,b,zero,shift,nohist = signals
    u = (2**1.5-1)/h.diagonal()[:50]
    f = h[:50]*u[:,None]
    np.fill_diagonal(f,0.)
    k = np.eye(50,100)-f
    m = k@x-u
    cap = np.r_[m.clip(0),x[50:]]

    def raw(use,depth):
        r = use*cap
        for _ in range(depth):
            r[:50] = use[:50]*(m+f@r).clip(0)
        return r

    def deliver(use,depth=1):
        r = raw(use,depth)
        return x-r*(10/max(10.,r.sum()))

    def gap(y):
        return float(np.max(1.5-np.log2(1+(2**1.5-1)*y[:50]/(u+f@y))))

    np.testing.assert_allclose(deliver(a),truth,atol=1e-11,rtol=0)
    weak = m < 0
    records = {"gap":gap(truth)}
    for depth in (1,2):
        upper = raw(np.ones(100),depth)
        # Even with maximal relief from others and zero self-withdrawal.
        impossible = 1.5-np.log2(1+(2**1.5-1)*x[:50]/(u+f@(x-upper)))
        records[f"impossible{depth}"] = bool(impossible.max()>1e-8)
        support = weak.copy()
        allowed = np.zeros(100,dtype=bool)
        for _ in range(depth+1):
            allowed |= (f[support]>0).any(0)
            support = allowed[:50]
        for tag,use in (("native",a),("all",np.ones(100)),("ancestors",allowed.astype(float)),
                        ("zero",zero),("shift",shift),("nohist",nohist)):
            records[f"{tag}{depth}"] = gap(deliver(use,depth))<=1e-8
        assert not (records[f"impossible{depth}"] and records[f"all{depth}"])
    mat = np.vstack([k,np.c_[np.eye(50),-f[:,50:]][~weak]])
    upper = np.r_[(m+f@cap).clip(0),x[50:]]
    upper[:50][weak]=0
    sol = linprog(np.ones(100),mat,np.r_[m,m[~weak]],bounds=np.c_[np.zeros(100),upper],
                  options={"primal_feasibility_tolerance":1e-9})
    if sol.success and sol.fun<=10+1e-9:
        q = sol.x
        alpha = np.zeros(100)
        for _ in range(120):
            room = np.r_[(m+f@(alpha*cap)).clip(0),x[50:]]
            alpha = np.divide(q,room,out=np.zeros_like(q),where=room>0).clip(0,1)
        assert gap(deliver(alpha))<=1e-8
        active = q>1e-10
        def mass(v):
            return float(q@v/q.sum())
        key = np.maximum(alpha,a)
        cost = raw(key,1).sum()
        signal = np.where(b<0,1.,a)
        def rate(y):
            return float(score(h[None],y[None,None])[0,0,0])
        used = (x-truth).sum()
        direction = raw(key,1)
        # A matched raw direction is diagnostic only; never increase the original budget.
        same = x-direction*min(1.,used/cost)
        base = rate(truth)
        idx = np.flatnonzero(active)
        other = np.flatnonzero((~active)&(raw(np.ones(100),1)>1e-12))
        assert len(other)>0
        def rank(v):
            diff = v[idx,None]-v[None,other]
            return float((q[idx]@((diff>0)+.5*(diff==0))).mean()/q[idx].sum())
        records.update(price_rank=rank(-b),use_rank=rank(a),positive_else=float((b[other]<0).mean()),
                       sign=gap(deliver(signal))<=1e-8,matched=gap(same)<=1e-8,
                       sign_rate=rate(deliver(signal))-base,all_rate=rate(deliver(np.ones(100)))-base,
                       lift_rate=rate(deliver(key))-base,lp_rate=rate(deliver(alpha))-base,
                       paid=float(used),min_support=float(q.sum()),lift_cost=float(min(10,cost)))
        records.update(visible=mass(b<0),actual=mass(a),muted=mass(zero),shifted=mass(shift),
                       prior=mass(nohist),ideal=mass(alpha),in_budget=bool(raw(a,1).sum()<=10),
                       supported=gap(deliver(np.where(active,alpha,a)))<=1e-8,
                       lift=gap(deliver(np.maximum(alpha,a)))<=1e-8,
                       mute_others=gap(deliver(a*active))<=1e-8,
                       full=gap(deliver(active.astype(float)))<=1e-8)
    return records


if __name__=="__main__":
    d = np.load(panel)
    rows = json.loads((old/"last.json").read_text())
    for seed in (0,1):
        p = np.load(old/f"B_net_{seed}_1.npy")[d["stage"]==0]
        signals = np.load(out/f"trace{seed}.npz")["signals"][d["stage"]==0]
        for row in rows:
            if row["seed"]==seed:
                i = row["case"]
                row.update(examine(d["h"][i],p[i,-2],signals[i],p[i,-1]))
                assert ("visible" in row)==row.get("replayed",False)
                assert not row["native1"]
    (out/"last.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
    for name,subset in [("all",rows),("hard",[r for r in rows if not r["necessary"]]),
                        ("known",[r for r in rows if "visible" in r])]:
        print(name,len(subset))
        print({k:sum(r[k] for r in subset) for k in subset[0] if isinstance(subset[0][k],bool)
               and all(k in r for r in subset)})
    print({k:np.mean([r[k] for r in rows if "visible" in r]).item()
           for k in ("visible","actual","muted","shifted","prior","ideal")})

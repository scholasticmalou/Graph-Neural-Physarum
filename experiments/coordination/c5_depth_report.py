"""Full-panel outcomes and fixed-prefix interventions. Diagnostics do not pick weights."""
import json
from pathlib import Path

import numpy as np
from experiments.coordination.wireless_external import score, sha, PINS

old = Path("archive/genfp_c5_sync_20261218")
out = Path("archive/genfp_c5_depth_20261218")
panel = old.parent/"genfp_c3_dist_20261217/held/draws.npz"


def check(h,p,ok):
    d = p[:,:-1]-p[:,1:]
    assert d.min()>-1e-10 and d.sum(2).max()<=10+1e-9
    g = h.copy()
    g[:,np.arange(100),np.arange(100)] = 0
    rate = np.log2(1+h.diagonal(axis1=1,axis2=2)[:,None]*p/(1+p@g.transpose(0,2,1)))
    gap = (1.5-rate[:,:,:50]).clip(0)
    assert np.diff(gap,axis=1).max()<1e-8
    good = gap.max(2)<=1e-8
    assert not good[~ok].any()
    best = np.where(good[ok],rate[ok].mean(2),-np.inf).max(1)
    return dict(t7=good[ok,:8].any(1),final=good[ok].any(1),q3=best>=3,q325=best>=3.25,
                rate=rate[:,-1].mean(1),gap=gap[:,-1].mean(1),move=d.sum((1,2)),best=best)


def effects(rows):
    changes = {}
    for metric in rows[0][0]:
        diff = []
        for new,ref in rows:
            x,y = new[metric],ref[metric]
            if metric=="best":
                valid = np.isfinite(x)&np.isfinite(y)
                diff.append(np.where(valid,x,0)-np.where(valid,y,0))
            else:
                diff.append(x.astype(float)-y)
        if metric=="best":
            n = sum(np.sum(np.isfinite(l["best"])&np.isfinite(r["best"])) for l,r in rows)
            changes[metric] = [int(n),float(np.sum(diff)/n)]
            continue
        delta = np.mean(diff,axis=0)
        boot = np.random.default_rng(505).choice(delta,(10000,len(delta))).mean(1)
        changes[metric] = [float(delta.mean()),*np.quantile(boot,[.025,.975]).tolist()]
    return changes


def main():
    gate = json.loads((out/"gate.json").read_text())
    assert gate["old"]==sha(old/"gate.json") and sha(panel)==PINS["fresh"]
    assert all(sha(out/k)==v for k,v in gate["files"].items())
    refs = json.loads((old/"gate.json").read_text())["models"]
    data = np.load(panel)
    h,ok = data["h"],data["feasible"]
    a = data["stage"]==0
    values,summary,equal = {},{},[]
    for name in sorted(gate["files"]):
        if not name.endswith(".npy"):
            continue
        key = name[:-4]
        assert sha(old/name)==refs[key]
        for depth,folder in enumerate((old,out),1):
            p = np.load(folder/name)
            np.testing.assert_allclose(p[:,0],data["p"],rtol=0,atol=1e-12)
            v = check(h,p[a],ok)
            values[depth,key] = v
            row = {k:int(x.sum()) if x.dtype==bool else float(x.mean())
                   for k,x in v.items() if k!="best"}
            for stage in (1,2):
                sel = data["stage"]==stage
                r = score(h[data["ids"][sel]],p[sel])
                assert (r[:,:,2]<=1e-8).all()
                row[f"start{stage}"] = float((r[:,-1,0]/r[:,0,0]-1).mean())
            summary[f"{depth}_{key}"] = row
            if depth==1 and key.startswith("B_net") and key.endswith("_1"):
                alt = np.load(out/f"trace{key.split('_')[2]}.npz")["other"][a]
                x = p[a,:-1]
                ref = p[a,1:]
                def match(y):
                    total = (x-y).sum(2)
                    return total
                u,v = match(ref),match(alt)
                common = np.minimum(u,v)
                def limited(y,amt):
                    return x+(y-x)*(common/np.maximum(amt,1e-30))[:,:,None]
                first,second = limited(ref,u),limited(alt,v)
                assert abs(match(first)-match(second)).max()<1e-10
                left,right = score(h,first),score(h,second)
                equal.append(dict(extra=float((v-u).mean()),gain=float((right-left)[:,:,0].mean()),
                                  gap=float((right-left)[:,:,1].mean()),
                                  rescued=int(((right[:,:,2]<=1e-8)&(left[:,:,2]>1e-8)).sum()),
                                  lost=int(((right[:,:,2]>1e-8)&(left[:,:,2]<=1e-8)).sum())))
    contrasts = {}
    for name,(d,f),(e,g) in [
            ("depth_on",(2,1),(1,1)),("depth_off",(2,0),(1,0)),("history",(2,1),(2,0))]:
        contrasts[name] = effects([(values[d,f"B_net_{seed}_{f}"],values[e,f"B_net_{seed}_{g}"])
                                   for seed in (0,1)])
    (out/"summary.json").write_text(json.dumps(dict(rows=summary,paired=contrasts,equal=equal),
                                               allow_nan=False,indent=2))


if __name__=="__main__":
    main()

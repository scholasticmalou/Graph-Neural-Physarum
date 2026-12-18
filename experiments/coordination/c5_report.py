"""C5 frozen audit. Score actual trajectories, not inner candidates."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.coordination.wireless_external import sha, score, PINS


def main(root, path):
    gate = json.loads((root/"gate.json").read_text())
    assert sha(path)==PINS["fresh"]==gate["panel"]
    batch = np.load(path)
    stage, ids = batch["stage"], batch["ids"]
    a = stage==0
    ok = batch["feasible"]
    h = batch["h"][ids]
    assert np.array_equal(ids[a],np.arange(512))
    u = (2**1.5-1)/h.diagonal(axis1=1,axis2=2)[:,:50]
    cross = h[:,:50]*u[:,:,None]
    cross[:,np.arange(50),np.arange(50)] = 0
    dist = np.load(root/"distance.npz")
    assert dist["d"].shape == (231,12,16)
    distances = dict(zip(dist["keys"],dist["d"].transpose(1,0,2),strict=True))
    table,values = {},{}
    for key in sorted(gate["models"])+["LP"]:
        f = root/(key+".npy")
        if key!="LP":
            assert sha(f)==gate["models"][key]
        power = np.load(f)
        sel = a if key=="LP" else np.ones(len(a),bool)
        x = power[a[sel]]
        np.testing.assert_allclose(power[:,0],batch["p"][sel],rtol=0,atol=1e-12)
        delta = -np.diff(power,axis=1)
        assert delta.min()>-1e-8 and delta.sum(2).max()<10+1e-7
        m = power[:,:,:50]-u[sel,None,:]-power@cross[sel].transpose(0,2,1)
        assert (m[:,1:]-np.minimum(0,m[:,:-1])).min()>-1e-7
        hh = batch["h"]
        r = score(hh,x)
        loss = np.maximum(0,1.5-np.log2(1+(2**1.5-1)*x[:,:,:50]/(x[:,:,:50]-m[a[sel]])))
        err = np.diff(loss,axis=1).max()
        if not key.startswith("A_") and key!="LP":
            assert err<1e-8, (key,err)
        passed = r[ok,:,2]<=1e-8
        assert not (r[~ok,:,2]<=1e-8).any()
        best = np.where(passed,r[ok,:,0],-np.inf).max(1)
        win = passed.any(1)
        values[key] = (win,best,passed[:,:8].any(1),r[:,-1,0],r[:,-1,1])
        row = dict(count=int(win.sum()),q3=int((best>=3).sum()),q325=int((best>=3.25).sum()),
                   t7=int(passed[:,:8].any(1).sum()),rate=float(r[:,-1,0].mean()),
                   gap=float(r[:,-1,1].mean()),worse=int((np.diff(loss,axis=1)>1e-8).any((1,2)).sum()),
                   worst_rise=float(err),move=float(delta[a[sel]].sum((1,2)).mean()))
        if key!="LP":
            for i in (1,2):
                s = score(h[stage==i],power[stage==i])
                row["gain"+str(i)] = float((s[:,-1,0]/s[:,0,0]-1).mean())
                row["held"+str(i)] = int((s[:,:,2]<=1e-8).all(1).sum())
        if key in distances:
            d = distances[key]
            if not key.startswith("A_"):
                assert np.isfinite(d).all() and np.diff(d,axis=1).max()<1e-6
            row.update(lost=int(np.isinf(d[:,-1]).sum()),
                       late=int((d[:,14]>10+1e-7).sum()),d1=float(np.median(d[:,1])))
        table[key] = row
        print(key,row["count"],row["q3"],round(row["rate"],4),row.get("lost"),flush=True)
    def pair(left,right,metric=0,goal=None):
        changes,quality=[],[]
        for seed in (0,1):
            l,r = values[left.format(seed)],values[right.format(seed)]
            x,y = l[metric],r[metric]
            bx,by = l[1],r[1]
            if goal is not None:
                x,y = bx>=goal,by>=goal
            changes.append(x.astype(float)-y)
            if metric==0:
                quality.extend(bx[x&y]-by[x&y])
        diff = np.mean(changes,0)
        bootstrap = np.random.default_rng(505).choice(diff,(10000,len(diff))).mean(1)
        return dict(delta=float(diff.mean()),ci=np.quantile(bootstrap,[.025,.975]).tolist(),
                    shared=len(quality),gain=float(np.mean(quality)) if quality else None)
    pairs = {name:pair(name+"_net_{}_1",name+"_net_{}_0") for name in ("old","A","B")}
    for mode in ("A","B"):
        for flag in ("0","1"):
            pairs[mode+flag] = pair(mode+"_net_{}_"+flag,"old_net_{}_"+flag)
    for name,other in (("sync","old_net_{}_1"),("history","B_net_{}_0")):
        for tag,i,g in (("t7",2,None),("q3",0,3),("q325",0,3.25),("rate",3,None),("gap",4,None)):
            pairs[name+"_"+tag] = pair("B_net_{}_1",other,i,g)
    print(pairs)
    (root/"report.json").write_text(json.dumps(dict(rows=table,pairs=pairs),indent=2,allow_nan=False))


if __name__=="__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv)>2 else Path("held/draws.npz"))

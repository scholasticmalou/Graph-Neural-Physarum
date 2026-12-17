"""Verify the one-price identity with the old dual midpoint supplied offline.
This is an algebra check on archived tensors, not a trained replacement.
"""
import csv
from p2_x16_closed import ROOT, source, read, sha, META, torch, np
from p2_x12_model import logits

def level(b,score,t):
    lo=score.amin(1)-80
    hi=score.amax(1)+80
    for _ in range(80):
        mid=(lo+hi)*.5
        high=(b*(score-mid[:,None]).sigmoid()).sum(1)>t*b.sum(1)
        lo,hi=torch.where(high,mid,lo),torch.where(high,hi,mid)
    return .5*(lo+hi)


def price(d,score):
    sign=d.sign()
    span=score.abs().amax(1)+80
    lo,hi=-span,span
    for _ in range(80):
        mid=(lo+hi)*.5
        high=(d*(score-sign*mid[:,None]).sigmoid()).sum(1)>0
        lo,hi=torch.where(high,mid,lo),torch.where(high,hi,mid)
    lam=.5*(lo+hi)
    return d*(score-sign*lam[:,None]).sigmoid(),lam


torch.set_num_threads(1)
rows=[]
for seed in (0,1):
    key=f"ratio10{seed}"
    file=source.OUT/(key+".json")
    assert sha(file)==META["jobs"][key]
    for name,field in read(file)["fields"].items():
        if not (name.endswith("_D") or name in ("300_N","300_event")):
            continue
        raw=source.FULL/key/(name+".npz")
        assert sha(raw)==field["raw"]
        steps=1 if name.endswith("_D") else 15
        with np.load(raw) as z:
            s,f,theta,c,u,p=(torch.from_numpy(z[k][:steps]).flatten(0,1)
                             for k in ("source","full","theta","change","credit","proposal"))
        d=f-s
        b=d.relu().sum(1)
        assert (b>0).all() and ((theta>0)&(theta<1)).all()
        q=logits(s,f,u)+c
        left=level(d.relu(),q,theta)
        right=level((-d).relu(),q,theta)
        midpoint=(left+right)/2
        a,lam=price(d,q-midpoint[:,None])
        point=s+a
        err=(point-p).abs().amax(1)
        net=(point.sum(1)-1).abs()
        effective=a.relu().sum(1)/b
        assert err.max()<3.e-12 and net.max()<3.e-12
        assert (effective-theta).abs().max()<2.e-9
        for j in range(len(theta)):
            rows.append(dict(panel=name,seed=seed,t=j//field["n"]+1,j=j%field["n"],
                theta=float(theta[j]),midpoint=float(midpoint[j]),price=float(lam[j]),
                mass=float(net[j]),error=float(err[j]),theta_error=float(abs(effective[j]-theta[j]))))
assert len(rows)==2384
file=ROOT/"GENFP_MICRO_COMPONENTS_2026-12-15_PRICE.csv"
with file.open("w",encoding="utf8",newline="") as stream:
    out=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
print(sha(file),max(r["error"] for r in rows),max(r["theta_error"] for r in rows))

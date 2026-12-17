"""C4-W native output, paid-record and fixed denominator comparisons."""
import csv
import json
from pathlib import Path

import numpy as np

from experiments.coordination.wireless_external import OUT, sha, panel, score

CUTS=(1,4,7,8,16)
TOL=1e-8


def load(name):
    p=OUT/(name+".npz")
    assert sha(p)==json.loads(p.with_suffix(".json").read_text())["data"]
    with np.load(p) as values:
        return dict(values)


def table(name,rows):
    with (OUT/(name+".csv")).open("w",newline="") as f:
        output=csv.DictWriter(f,fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)


def prepare():
    h,ok=panel("fresh")
    data=load("reused")
    np.testing.assert_array_equal(data.pop("possible"),ok)
    a=load("admm")
    np.testing.assert_allclose(a["values"][:,1:],score(h,a["power"]),atol=1e-12)
    data["admm"]=a["values"]
    pi=load("projection")
    ids=pi["ids"]
    np.testing.assert_array_equal(ids,np.flatnonzero(ok))
    audit=[]
    for name,p in pi.items():
        if name=="ids" or name.startswith("kkt"):
            continue
        box=np.maximum(-p,p-1.).max(1).clip(min=0)
        s=score(h[ok],np.clip(p,0.,1.)[:,None])[:,0]
        valid=box<=1e-10
        diff=np.abs(p-pi["qp_"+name[-1]]).max(1) if name[0].isdigit() else np.zeros(len(p))
        audit.append(dict(method=name,box_ok=valid.sum(),max_box=box.max(),
                     delivered=(valid&(s[:,2]<=TOL)).sum(),max_short_after_box=s[:,2].max(),
                     median_distance_qp=np.median(diff) if name[0].isdigit() else None,
                     max_distance_qp=diff.max() if name[0].isdigit() else None))
        s[~valid]=np.nan
        full=np.full((len(h),1,3),np.nan)
        full[ok,0]=s
        data[name]=full
    table("projection_check",audit)
    np.savez_compressed(OUT/"evaluation.npz",possible=ok,**data)


def returns(scores,k):
    vals=scores[:,:k]
    eligible=(vals[:,:,2]<=TOL)&np.isfinite(vals).all(-1)
    candidate=np.where(eligible,vals[:,:,0],-np.inf)
    slot=candidate.argmax(1)
    found=eligible.any(1)
    return np.where(found,candidate.max(1),np.nan),np.where(found,slot+1,-1)


def paired(label,trial,ref,a,b,ids,weights):
    x,y=a[ids],b[ids]
    same=np.isfinite(x)&np.isfinite(y)
    gain=np.where(same,x-y,0.)
    den=weights@same
    mean=np.divide(weights@gain,den,out=np.full(len(den),np.nan),where=den>0)
    ci=np.nanpercentile(mean,[2.5,97.5]) if same.any() else [None,None]
    delta=np.isfinite(x).astype(int)-np.isfinite(y)
    di=np.percentile(100*(weights@delta)/len(ids),[2.5,97.5])
    return dict(budget=label,method=trial,against=ref,common=same.sum(),
                gained=(delta==1).sum(),lost=(delta==-1).sum(),
                achieved_delta_pp=100*delta.mean(),delta_lo=di[0],delta_hi=di[1],
                rate=x[same].mean() if same.any() else None,reference=y[same].mean() if same.any() else None,
                rate_delta=gain[same].mean() if same.any() else None,rate_lo=ci[0],rate_hi=ci[1],
                wins=(gain>1e-10).sum(),losses=(gain< -1e-10).sum())


def summarize(root=OUT):
    with np.load(root/"evaluation.npz") as f:
        data=dict(f)
    ok=data.pop("possible")
    ids=np.flatnonzero(ok)
    assert len(ok)==512 and len(ids)==231
    pools,rows,details,pairs=[],[],[],[]
    chosen={}
    for name,track in data.items():
        native=len(track[0])
        full=native>1
        if full:
            assert np.isfinite(track).all() and not (track[~ok,:,2]<=TOL).any()
        for k in sorted(set(CUTS+((2,3,6,11,21,31,51) if name=="admm" else ()))):
            n=min(native,k)
            last=track[:,n-1]
            for group,keep in [("all",np.ones(len(ok),bool)),("possible",ok),("impossible",~ok)]:
                if not full and group!="possible":
                    continue
                good=keep&np.isfinite(last).all(1)
                pools.append(dict(method=name,budget=k,used=n,group=group,total=keep.sum(),
                            valid=good.sum(),rate=last[good,0].mean() if good.any() else None,
                            deficit=last[good,1].mean() if good.any() else None,
                            eligible=(last[good,2]<=TOL).sum()))
            val,at=returns(track,k)
            chosen[name,k]=val
            rows.append(dict(method=name,budget=k,used=n,found=np.isfinite(val[ok]).sum(),
                             at_q2_98=(val[ok]>=2.98).sum(),at_q3=(val[ok]>=3.).sum(),
                             at_q3_25=(val[ok]>=3.25).sum(),at_q3_5=(val[ok]>=3.5).sum(),
                             last=(last[ok,2]<=TOL).sum()))
            for i in ids:
                details.append(dict(method=name,budget=k,case=i,paid_index=at[i],
                                  rate=val[i] if at[i]>=0 else None))
    weights=np.random.default_rng(741).multinomial(len(ids),np.ones(len(ids))/len(ids),5000)
    for seed in (0,1):
        q=f"qp_{seed}"
        d=f"relay{seed}"
        for x,y in [(d,"admm"),(d,q),(d,"constant"),(d,f"credit{seed}"),(q,"constant"),(q,"admm")]:
            for k in CUTS:
                pairs.append(paired(k,x,y,chosen[x,k],chosen[y,k],ids,weights))
        pairs.append(paired("native-best",d,"admm",chosen[d,16],chosen["admm",51],ids,weights))
    table("native",pools)
    table("returns",rows)
    table("matches",pairs)
    table("records",details)
    print("summary",len(data),len(details),"cases")
    for row in rows:
        if row["budget"] in (16,51):
            print(*[row[k] for k in ("method","budget","found","last","at_q3","at_q3_25")])


if __name__=="__main__":
    import sys
    if "--reuse" not in sys.argv:
        prepare()
    summarize()
    inputs=[f for f in OUT.iterdir() if f.suffix in (".csv",".json",".npz",".pt") and f.name!="manifest.json"]
    (OUT/"manifest.json").write_text(json.dumps(dict(script=sha(__file__),
        files={p.name:sha(p) for p in sorted(inputs)}),indent=2))

"""Group by seed and operating point; no resampling of dependent trajectory steps."""
from pathlib import Path
import json
import numpy as np

def summarize(data):
    g=data['grad']
    active=(data['mass']<10-1e-7)&(data['norm']>1e-7)
    saturated=data['mass']>10+1e-7
    def ratio(key,den,mask):
        return (data[key][mask].sum(axis=0)/data[den][mask].sum(axis=0)).tolist()
    total,diff=data['total'],data['diff']
    def norm(v):
        return np.linalg.norm(v,axis=-1)
    def mag(v):
        return float(norm(v).sum())
    def combine(v):
        return np.stack([v[i:i+96].sum((0,1)) for i in range(0,len(v),96)])
    co=total-diff
    ix=data['finite'][:,0]>0
    base,lower,higher=data['finite'][ix,1:4].T
    result=dict(active=int(active.sum()),saturated=int(saturated.sum()),steps=int(active.size),
                center=ratio('center','grad',active),tangent=ratio('tangent','grad',active),
                tangent_median=np.median(data['tangent'][active]/g[active].clip(1e-30),axis=0).tolist(),
                per_dim=(ratio('center','grad',active)[2]/max(1e-18,1-ratio('center','grad',active)[2])/99),
                jac_center=ratio('jcenter','jac',active),update_center=ratio('pcenter','pred',active),
                jac_sat=ratio('jcenter','jac',saturated),update_sat=ratio('pcenter','pred',saturated),
                step_ratio=mag(diff)/mag(co),batch_ratio=mag(combine(diff))/mag(combine(co)),
                retain_diff=mag(combine(diff))/mag(diff),retain_common=mag(combine(co))/mag(co),
                n=int(ix.sum()),improved=int((lower<base-1e-12).sum()),
                better_than_reverse=int((lower<higher-1e-12).sum()),
                lost=int((lower>base+1e-12).sum()),error=float(data['finite'][:,-1].max()),
                avg_drop=float((base-lower).mean()),median_drop=float(np.median(base-lower)))
    for t in (0,14):
        sel=np.zeros_like(active)
        sel[:,t]=active[:,t]
        if sel.any():
            result[f't{t}']=[int(sel.sum()),ratio('tangent','grad',sel)[2],
                             ratio('jcenter','jac',sel),ratio('pcenter','pred',sel)]
    return result


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    results={}
    for seed in range(2):
        for epoch in (0,6):
            key=f'g{epoch}_{seed}'
            with np.load(root/(key+'.npz')) as data:
                assert np.array_equal(data["order"],np.random.default_rng(1731100+seed).permutation(len(data["order"])))
                results[key]=summarize(data)
    (root/'gradient.json').write_text(json.dumps(results,indent=2,allow_nan=False))

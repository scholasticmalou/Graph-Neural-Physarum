"""X8 verification only. Open archived outcomes after the choice hashes are sealed."""
from pathlib import Path
import torch
import numpy as np
from p2_assess_pair_run import (OLD,OUT,GUARD,PHASE,CHECK,SPLITS,JOBS,stamp,source,
                                read,sha,ops,save,pack,no_solve,panels)
from p2_assess_pair_core import intervals,TOL


def check(slot,meta,digest,graph,occluded):
    chosen=OUT/(slot+"_choice.npz")
    assert sha(chosen)==meta["choice"]
    path,desc=source(meta["label"],meta["split"],meta["policy"])
    left=OUT/"endpoint_x7"/(slot+".npz")
    assert sha(left)==digest and abs(ops.POWER)>0
    with np.load(chosen) as a,np.load(left) as other,np.load(path) as original:
        ids=a["index"]
        t=a["t"]
        assert np.array_equal(ids,other["index"]) and np.array_equal(t,other["step"])
        n=len(ids)
        def candidates(key,alt):
            actual=original[key][ids,t+1]
            paired=other[alt][2*n:]
            assert actual.shape==paired.shape
            order=(actual,paired) if meta["policy"]=="p" else (paired,actual)
            return torch.from_numpy(np.stack(order,axis=1))
        p=candidates("P","pressure")
        q=candidates("Q","flow")
        G=candidates("G","conduct")
        y=candidates("x","x")
        err=abs(y.numpy()-a["y"]).max()
        assert err<1.e-10
        cur=torch.from_numpy(a["q"])
        step=torch.from_numpy(a["drop"])
        gt=graph.slice(torch.from_numpy(ids))
        flow=ops.Flow(gt)
        cap=flow.cap[:,None,:]
        floor=flow.min[:,None,:]
        truth=intervals(G,step[:,None],cur[:,None],cap,floor)
        mass=[]
        for i in range(2):
            drop=flow.drop(p[:,i])
            torch.testing.assert_close(q[:,i],G[:,i]*drop,rtol=1.e-10,atol=1.e-10)
            torch.testing.assert_close(p[:,i][gt.fixed_mask],gt.bc_pressure[gt.fixed_mask])
            mass.append(float(flow.net(q[:,i]).abs().max()))
            co=gt.coordinates()
            co.require_feasible(y[:,i])
            d=co.to_native(y[:,i])
            d=torch.where(occluded[ids],(d*.05).clamp_min(1.5),d)
            conduct,_=ops.physics.conductance_nl_min_mmhg(d,gt.lengths,gt.hematocrit,gt.edge_mask,in_vivo=gt.in_vivo)
            torch.testing.assert_close(G[:,i],conduct,atol=1.e-12,rtol=1.e-10)
        assert max(mass)<1.e-8
        real=(q*q/torch.where(G>0,G,1.)).sum(-1)
        actual_col=0 if meta["policy"]=="p" else 1
        np.testing.assert_allclose(original["power"][ids,t+1],ops.POWER*real.numpy()[:,actual_col],rtol=1.e-9)
        cand=other["candidates"]
        truth_fail=cap&((floor-q.abs())>TOL)
        assert np.array_equal(truth_fail[:,actual_col].numpy(),cand[:,0])
        assert np.array_equal(truth_fail[:,1-actual_col].numpy(),cand[:,3])
        diff=(q-truth["center"]).abs()-truth["radius"]
        bound=torch.maximum(real-truth["upper"],truth["lower"]-real)
        assert float(diff.max())<=1.e-8 and float(bound.max())<1.e-7
        cost=pack(OUT/(slot+"_audit.npz"),indices=ids,t=t,pressure=p,flow=q,conduct=G,y=y,
                  actual=real,loss=truth_fail,power_unit=np.array(ops.POWER),
                  **{"known_"+k:v for k,v in truth.items()})
    return dict(file=cost,ids=n,mass=max(mass),allocation=float(err),power=float(bound.max()),
                flow=float(diff.max()),truth=digest,source=desc["files"][path.name])


def main():
    torch.set_num_threads(1)
    frozen=read(PHASE)
    assert frozen["stamp"]==stamp() and frozen["guard"]==sha(GUARD)
    assert sha(OLD/"extract/endpoint.json")=="f5dbc0f5efce14583affc81807d3c9db471a8844abc067f5834610e8312a099a"
    source_receipt=read(OLD/"extract/endpoint.json")
    restored=OUT/"endpoint_x7/manifest.json"
    recovery=read(restored)
    assert recovery["source"]==sha(OLD/"extract/endpoint.json") and recovery["choice"]==sha(PHASE)
    assert len(set(r["file"] for r in recovery["items"]))==len(frozen["runs"])
    assert all(sha(OUT/(slot+"_choice.npz"))==v["choice"] for slot,v in frozen["runs"].items())
    assert not CHECK.exists()
    groups=panels()
    stats={}
    ks=[(j,z,p) for j in JOBS for z in SPLITS for p in ("z","p")]
    for (model,part,pol),rec in zip(ks,source_receipt["ledger"],strict=True):
        slot=f"{model}_{part}_{pol}"
        assert rec["file"]==f"{part}_{pol}.npz"
        stats[slot]=check(slot,frozen["runs"][slot],rec["digest"],groups[part][0]["D"],groups[part][1])
    assert sum(v["ids"] for v in stats.values())==4072
    save(CHECK,dict(code=sha(Path(__file__)),selection=sha(PHASE),origin=sha(OLD/"extract/endpoint.json"),
                    complete=stats,additional_solves=0,recovery=sha(restored),
                    archive_solves=sum(v["restored_solves"] for v in recovery["items"])))
    print("VERIFIED",sha(CHECK))


if __name__=="__main__":
    with torch.no_grad(),no_solve():
        main()

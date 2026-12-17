"""Independent X5b ledger from archived fields, no learning, model or equilibrium pass."""
from pathlib import Path
import sys

import numpy as np
import torch

from p2_passive_probe import OUT, read, save, sha, ops, dataset
from p2_passive_replay import passed


def validate(g,oc,raw,small):
    ids=raw["index"]
    def flat(key, steps):
        return small[key].reshape(len(ids),steps)
    graph=g.slice(ids)
    x=raw["x"]
    q,p,G=raw["Q"],raw["P"],raw["G"]
    assert np.isfinite(x).all() and np.isfinite(G).all()
    np.testing.assert_allclose(x.sum(-1),1.,atol=1.e-10,rtol=0.)
    coord=graph.coordinates()
    lo,hi=coord.lower.numpy()[:,None],coord.upper.numpy()[:,None]
    assert (x>=lo-1.e-10).all() and (x<=hi+1.e-10).all()
    diam=torch.stack([coord.to_native(row) for row in torch.from_numpy(x.transpose(1,0,2))])
    diam=torch.where(oc[ids][None],(diam*.05).clamp_min(1.5),diam)
    law,_=ops.physics.conductance_nl_min_mmhg(diam,graph.lengths,graph.hematocrit,graph.edge_mask,
                                               in_vivo=graph.in_vivo)
    np.testing.assert_allclose(G,law.transpose(1,0).numpy(),rtol=1.e-10,atol=1.e-10)
    edge=graph.edge_index.numpy()
    src,dst=edge[:,0],edge[:,1]
    diff=np.take_along_axis(p,src[:,None],axis=2)-np.take_along_axis(p,dst[:,None],axis=2)
    np.testing.assert_allclose(G*diff,q,atol=1.e-10,rtol=1.e-10)
    incident=np.zeros((len(q),p.shape[-1],q.shape[-1]))
    ij=np.arange(len(q))[:,None],np.arange(q.shape[-1])[None,:]
    incident[ij[0],src,ij[1]]=1.
    incident[ij[0],dst,ij[1]]-=1.
    flux=q@incident.transpose(0,2,1)
    remain=np.where(graph.fixed_mask.numpy()[:,None],0.,flux-graph.node_inflow.numpy()[:,None])
    peak=abs(remain).max()
    assert peak<1.e-8,peak
    fixed=np.where(graph.fixed_mask.numpy()[:,None],p-graph.bc_pressure.numpy()[:,None],0.)
    assert abs(fixed).max()<1.e-9
    P=(q*diff).sum(-1)*ops.POWER
    np.testing.assert_allclose(P,raw["power"],atol=1.e-9,rtol=1.e-9)
    target=graph.q_min_capillary.numpy()[:,None]
    cap=graph.capillary_mask.numpy()[:,None]&graph.edge_mask.numpy()[:,None]
    deficit=np.where(cap,(target-abs(q)).clip(min=0.),0.)
    np.testing.assert_allclose(deficit,raw["deficit"],rtol=0.,atol=1.e-11)
    ok=(deficit<=1.e-6).all(-1)
    assert np.array_equal(ok,flat("ok",16))
    rho=np.log1p(((deficit[:,1:]-1.e-6).clip(min=0.)/np.maximum(.1,target)).max(-1))
    e=np.log(P[:,1:]/P[:,0:1])
    np.testing.assert_allclose(e,flat("energy",15),rtol=1.e-9,atol=1.e-10)
    np.testing.assert_allclose(rho,flat("rho",15),rtol=1.e-9,atol=1.e-11)
    s,f=raw["s"],raw["f"]
    step=flat("dose",15)
    tv=lambda a,b:abs(a-b).sum(-1)/2
    B=tv(f,s)
    err=np.maximum(abs(tv(s,x[:,1:])-step*B),abs(tv(f,x[:,1:])-(1.-step)*B)).max()
    assert err<3.e-12
    np.testing.assert_allclose(tv(x[:,:-1],x[:,1:]),flat("move",15),atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(B,flat("exchange",15),atol=1.e-12,rtol=0.)
    return dict(n=len(ids),mass=peak,budget=err,power=abs(P-raw["power"]).max())


def audit(key,engine):
    g,mask,keys=dataset(int(key[-1]))
    folder=OUT/("b_"+key)
    files={}
    for name,width in (("one",28),("head",6)):
        report=read(folder/(name+".json"))
        assert report["lock"]["source"]==passed() and report["lock"]["engine"]==engine
        assert sha(folder/(name+".npz"))==report["data"]
        with np.load(folder/(name+".npz")) as z:
            all_rows={k:z[k] for k in ("rho","ok","old","time","energy","dose","move","exchange")}
        out=[]
        for i,group in enumerate(report["batches"]):
            pos=i*width
            fn=folder/(name+f"_{pos:03d}")
            assert group==read(fn.with_suffix(".json"))
            assert sha(fn.with_suffix(".npz"))==group["metrics"]
            assert sha(fn.with_suffix(".full.npz"))==group["fields"]
            with np.load(fn.with_suffix(".npz")) as short,np.load(fn.with_suffix(".full.npz")) as raw:
                assert all(np.array_equal(short[k],v[pos:pos+width]) for k,v in all_rows.items())
                out.append(validate(g,mask,raw,short))
        led=sum(x["n"] for x in out)*16
        assert led==report["systems"]
        files[name]=dict(sha=sha(folder/(name+".json")),systems=led,
                         peak={v:float(max(y[v] for y in out)) for v in ("mass","power","budget")})
        print(key,name,files[name],flush=True)
    return files


if __name__=="__main__":
    torch.set_num_threads(1)
    done=read(OUT/"b_done.json")
    assert done["source"]==passed() and done["gate"]==sha(OUT/"b_gate.json")
    sig=read(OUT/"b_gate.json")["code"]
    assert sig==sha(Path(__file__).with_name("p2_passive_probe.py"))
    values={}
    for key,item in done["jobs"].items():
        record=OUT/f"verified_{key}.json"
        if not record.exists():
            save(record,dict(lock=sha(Path(__file__)),data=audit(key,sig)))
        token=read(record)
        assert token["lock"]==sha(Path(__file__))
        assert {k:v["sha"] for k,v in token["data"].items()}==item["files"]
        values[key]=token["data"]
    assert len(values)==4
    save(OUT/"verified.json",dict(results=values,code=sha(Path(__file__)),jobs=sha(OUT/"b_done.json")))

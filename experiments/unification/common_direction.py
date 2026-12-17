"""Replay the first step and the two paths at matched material travel."""
import sys
import json
import csv
import time
import numpy as np

from common_anchors import U3, HERE, Water, torch, digest, hw


def steps(x):
    return (x[1:]-x[:-1]).abs().sum(-1)*.5


def interpolate(path,at):
    d=steps(path)
    route=torch.cat([d[:1]*0,d.cumsum(0)])
    idx=(route[1:]<at).sum(0).clamp_max(len(d)-1)
    ids=torch.arange(len(at))
    offset=route[idx,ids]
    span=d[idx,ids]
    k=((at-offset)/span.masked_fill(span==0,1.)).clamp(0.,1.)
    start=path[idx,ids]
    end=path[idx+1,ids]
    y=start+k[:,None]*(end-start)
    torch.testing.assert_close(offset+.5*(y-start).abs().sum(1),at,atol=1e-11,rtol=1e-11)
    return y,idx+k


@torch.no_grad()
def evaluate():
    torch.set_num_threads(1)
    assert digest(HERE/"proof.json")=="f56d48d89c2c91d4a0b960f7900c56b0ce9f4f1ef58f0a719a132b1423224f72"
    assert digest(HERE/"w1.npz")==json.loads((HERE/"proof.json").read_text())["raw"]
    rows=[]
    with np.load(HERE/"w1.npz") as pack:
        for no,(n,head) in enumerate(((22,100),(22,85),(42,100),(42,85)),12):
            ds=Water(n,head)
            tag=f"water{no:03d}"
            with np.load(U3/f"output/{tag}.npz") as d:
                for seed in (0,1):
                    k=f"{tag}/{seed}"
                    a,b=[torch.from_numpy(z) for z in (d[f"local{seed}/x"],pack[k+"/x"])]
                    np.testing.assert_array_equal(a[0],b[0])
                    ca,cb=steps(a),steps(b)
                    for phase,tv in (("first",torch.minimum(ca[0],cb[0])),
                                     ("path",torch.minimum(ca.sum(0),cb.sum(0)))):
                        fields=dict(tv=tv,initial=pack[k+"/min_head"][0],start=pack[k+"/diss_kw"][0])
                        for name,path in (("local",a),("w1",b)):
                            y,t=interpolate(path,tv)
                            ds.co.require_feasible(y)
                            if phase=="first":
                                assert t.max()<1+1e-8
                            sol=hw.solve_hazen_williams(ds.co.to_native(y),ds.g)
                            j=sol["diss_kw"][:,0]
                            if phase=="path":
                                at_end=(steps(path).sum(0)<=tv+1.e-12)
                                prev=d[f"local{seed}/j"][-1] if name=="local" else pack[k+"/diss_kw"][-1]
                                torch.testing.assert_close(j[at_end],torch.from_numpy(prev)[at_end],atol=1.e-6,rtol=1.e-7)
                            fields[name+"_cost"]=j
                            fields[name+"_head"]=sol["min_head"][:,0]
                            fields[name+"_at"]=t
                        for i,key in enumerate(ds.keys):
                            rows.append(dict(graph=key,index=i,n=n,head=head,seed=seed,phase=phase,
                                **{z:q[i].item() for z,q in fields.items()}))
    path=HERE/"direction.csv"
    with path.open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    assert len(rows)==256
    print("PASS",digest(path))


if __name__=="__main__":
    with hw.track_gga_calls() as costs:
        evaluate()
    print(costs.to_dict())

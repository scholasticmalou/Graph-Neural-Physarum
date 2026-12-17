"""Rescore every delivered design independently of the training loop and check shared readout range."""
import csv
import argparse
import json
from pathlib import Path
import torch
from eval_genfp_factorized_main import _groups
from run_neural_physarum_v2 import _chart,_chunks
from src.neural_physarum_v2 import uniform_native_shares
from src.determinism import batch_fingerprint
from formal_linear import score
from formal_summary import BASE


@torch.no_grad()
def audit():
    parser=argparse.ArgumentParser()
    parser.add_argument("--uncapped",action="store_true")
    free=parser.parse_args().uncapped
    name=BASE+("_FREE" if free else "")
    torch.set_num_threads(1)
    designs={}
    for d in [*Path("linear").glob("np*/designs.pt"),
              *Path("linear_free" if free else "linear").glob("[pf]??/designs.pt")]:
        tag=d.parent.name
        rows=json.loads((d.parent/"frozen.json").read_text())["rows"]
        x=torch.load(d,map_location="cpu",weights_only=True)
        designs[tag]={(r["group"],r["key"],r["idx"]):(v,r) for v,r in zip(x,rows,strict=True)}
    assert len(designs)==15
    records=[]
    for group,key,pool in _groups():
        for i,g in enumerate(_chunks(pool,1)):
            ch=_chart(g)
            mask=ch.edge_mask
            m=int(mask.sum())
            u=uniform_native_shares(ch)
            fp=batch_fingerprint(g)
            for label,subset in designs.items():
                y,r=subset.pop((group,key,i))
                assert r["inputs"]==fp and torch.isfinite(y).all()
                assert not y[~mask].any()
                try:
                    check=score(y,g,ch)
                except FloatingPointError as err:
                    assert r["failure"]==str(err)=="Kirchhoff mass balance residual exceeds tolerance"
                    check={"J":None,"feasible":False}
                assert r["feasible"]==check["feasible"] and r["J"]==check["J"]
                d=y[mask]-u[mask]
                # If x=P(y), y_i=x_i+tau on free coordinates, <= at the floor, >= at the cap.
                # The raw prediction y_i belongs to [u_i-2/m,u_i+2/m].
                allow_hi=y[mask] < ch.upper[mask].clamp_max(1.)-1e-10
                allow_lo=y[mask] > ch.lower[mask]+1e-10
                a=(u[mask]-y[mask]-2/m)[allow_hi].max().item()
                b=(u[mask]-y[mask]+2/m)[allow_lo].min().item()
                records.append(dict(method=r['method'],seed=r['seed'],group=group,key=key,idx=i,
                    inputs=fp,split=key if group=="synthetic" else group,m=m,
                    score_ok=r["J"] is not None,max_raw_scale=float(m*d.abs().max()),
                    raw_unreachable=int(float(d.abs().max())>2/m+1e-9),
                    projection_unreachable=int(a>b+1e-9),gap=m*(a-b),
                    floor_rate=float((y[mask] <= ch.lower[mask]+1e-9).double().mean())))
    assert all(not v for v in designs.values()) and len(records)==1920
    with open(name+"_DESIGNS.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
    for name in ('np','pi','fs'):
        for split in ('id','ood50','ood100','sndlib','ieee','tokyo'):
            rr=[r for r in records if r['method']==name and r['split']==split]
            print(name,split,len(rr),sum(r['raw_unreachable'] for r in rr),sum(r['projection_unreachable'] for r in rr))
    if not free:
        assert not any(r["projection_unreachable"] for r in records if r["method"]=="pi")


if __name__=='__main__':
    audit()

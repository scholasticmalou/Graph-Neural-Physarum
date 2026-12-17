"""Post-lock pressure footprint: affected user nodes, not just the worst deficit."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

import train_genfp_water_a2 as a
from evaluate_genfp_water_a3 import locked
from src.hanoi_hydraulics import solve_hazen_williams


def footprint(g,x,chart,tol):
    user=g.node_mask.bool() & ~g.effective_res_mask()
    H=solve_hazen_williams(chart.to_native(x),g)["H"]
    loss=(g.effective_h_min(dtype=H.dtype)[:,None]-H).clamp_min(0).amax(1)*user
    assert torch.isfinite(loss).all()
    count=(loss>tol).sum(-1)
    return [dict(depth=d,users=u,affected=n,share=n/u)
            for d,u,n in zip(loss.amax(-1).tolist(),user.sum(-1).tolist(),count.tolist(),strict=True)]


def audit_seed(seed):
    meta=json.loads(Path(f"out/cold{seed}/manifest.json").read_text())
    graphs=a.verify_panels(a.PANEL,"cpu")[0]["train"]
    rows=[]
    for j,order in enumerate(meta["schedule"]):
        block=[]
        for b in order:
            ids,pipes=torch.tensor(b["ids"]),torch.tensor(b["pipes"])
            for head,g in enumerate(graphs):
                t=len(rows)+len(block)
                step=t//len(ids)
                x,_=torch.load(f"starts/{seed}_{step:03d}.pt",weights_only=True)
                assert a.sha256_tensors({"start":x,"pipes":pipes,"ids":ids})==meta["starts"][step]
                chart,live,_=a.condition(g.slice(ids),x,pipes,True)
                batch=footprint(live,x,chart,a.TOL)
                block.extend(dict(r,step=step,head=head) for r in batch)
        assert sum(r["affected"]>0 for r in block)==meta["history"][j]["under"]
        rows.extend(block)
    assert len(rows)==1536
    return rows


def audit_city(name):
    import evaluate_genfp_water_a1 as real
    g,adapter,_=real.real(name,"cpu")
    rows=json.loads(Path(f"eval/{name}.json").read_text())
    ref=json.loads(Path(f"a1/out/{name}.json").read_text())
    rows.extend(r for r in ref["runs"] if r["method"]=="probe")
    out={}
    for row in rows:
        series=[]
        for point in row["path"]:
            x=torch.tensor([point["material"]],dtype=torch.float64)
            r,=footprint(g,x,adapter.coordinates(g),real.SERVICE_TOL_M)
            assert math.isclose(r["depth"],point["nom_max_deficit"],abs_tol=1e-8,rel_tol=1e-8)
            series.append(r)
        out[row["method"]+str(row["seed"])]=series
    return out


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("key",choices=["0","1","hanoi","modena","pescara"])
    key=p.parse_args().key
    torch.set_num_threads(1)
    a.enable_strict_determinism(0)
    locked()
    data=audit_seed(int(key)) if key.isdigit() else audit_city(key)
    a._write_json(Path(f"eval/exposure_{key}.json"),data)
    if key.isdigit():
        for field in ("depth","share","affected"):
            z=[r[field] for r in data if r["affected"]]
            print(key,field,len(z),np.quantile(z,[.5,.9,1]))
    else:
        for tag,x in data.items():
            print(key,tag,x[0],x[-1])


if __name__=="__main__":
    main()

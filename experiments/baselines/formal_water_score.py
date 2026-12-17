"""Shared one-at-a-time terminal evaluation. No fit, selection or after-the-fact repair."""
import argparse
from dataclasses import asdict
from pathlib import Path
import time

import torch
import formal_water as t
from src.determinism import batch_fingerprint, sha256_file, sha256_tensors, enable_strict_determinism
from src.genfp_single_preview import SingleWater
from src.genfp_water_load_observation import WaterLoadMean
from src.genfp_service_paths import ServicePaths
from src.genfp_global_service import GlobalService
from src.hanoi_hydraulics import HydraulicConvergenceError,track_gga_calls
from src.neural_physarum_v2 import uniform_native_shares
from run_neural_physarum_v2 import _write_json
import evaluate_competition as comp

CITIES=("balerma","zhijiang","modena","pescara","hanoi")
METHODS=("plain","pi","fs")
PANEL="edc7b75de78450c1fb136971d2f575091439541ca36a5088f3190b44ee7a9d52"
TOL=1.e-4


def lock(method,s):
    name=method+str(s)
    if method=="plain":
        stamp=t.read(t.PLAIN/"sealed.json")["runs"][name]
        path=t.PLAIN/name/"e12.pt"
        m=WaterLoadMean(enabled=True)
        m.service_paths=ServicePaths("both",32)
        m.global_service=GlobalService(32)
        m=SingleWater(m,"plain").double()
    else:
        root=Path(name)
        stamp=t.read(root/"done.json")
        assert stamp["steps"]==1152 and stamp["examples"]==19968
        assert stamp["code"]==sha256_file(t.__file__) and stamp["history"]==sha256_file(root/"history.json")
        assert stamp["plan"]==t.read(f"{method}_cpu_cost.json")["schedules"][s]
        m=t.Predictor().double()
        path=root/"final.pt"
    assert stamp["weights"]==sha256_file(path)
    m.load_state_dict(torch.load(path,weights_only=True))
    if method=="plain":
        assert stamp["state"]==sha256_tensors(m.state_dict())
    return m.eval().requires_grad_(False),stamp["weights"]


@torch.no_grad()
def metric(g,adapter,x):
    c=adapter.coordinates(g)
    c.require_feasible(x,atol=1e-8)
    z=t.water_score(x,c,g,adapter)
    assert adapter.lambda_fail==0 and torch.equal(z["total"],z["nom_obj"])
    vals=[float(z[k]) for k in ("total","nom_diss_kw","nom_max_deficit","nom_head_pen")]
    assert torch.isfinite(torch.tensor(vals)).all()
    return dict(J=vals[0],kW=vals[1],gap=vals[2],penalty=vals[3],ok=vals[2]<=TOL)


def one(m,method,g,x,old,x0,adapter):
    start=metric(g,adapter,x)
    c=adapter.coordinates(g)
    assert adapter.lambda_fail==0.
    tic=time.monotonic()
    failure=None
    with track_gga_calls() as meter:
        try:
            if method=="plain":
                assert asdict(t.ADAPTER)==asdict(adapter)
                with torch.no_grad():
                    path=comp.train.steps(m,"path",old,g,x0,x)[0]
                y,it=path[-1],0
                assert torch.equal(path[0],x) and len(path)==16
            else:
                orig=t.ADAPTER
                try:
                    t.ADAPTER=adapter
                    y,_,it=t.predict(m,method,g,x,False)
                finally:
                    t.ADAPTER=orig
        except HydraulicConvergenceError as exc:
            failure="repair: "+str(exc)
            y,it=None,0
    seconds=time.monotonic()-tic
    assert meter.n1_calls==0
    first=dict(J=None,kW=None,gap=None,penalty=None,ok=False)
    residual=None
    if y is not None:
        mask=c.edge_mask
        residual=max(abs(float(y.sum())-1),float((y-c.upper)[mask].max()),
                     float((c.lower-y)[mask].max()),0.)
        try:
            first=metric(g,adapter,y)
        except HydraulicConvergenceError as exc:
            failure="score: "+str(exc)
    return dict(start=start["gap"],start_J=start["J"],material=residual,seconds=seconds,
                calls=meter.total_calls,empty=meter.other_calls,admm=it,failure=failure,**first),y


def city(m,method,s,name):
    from evaluate_genfp_water_a1 import real
    g,a,_=real(name,"cpu")
    c=a.coordinates(g)
    x=uniform_native_shares(c)
    same=t.read(t.PLAIN/"eval"/f"{name}_cpu.json")
    assert same["adapter"]==asdict(a) and same["lower"]==c.lower[0].tolist() and same["upper"]==c.upper[0].tolist()
    reference=t.read(t.PLAIN/"eval"/f"{name}_cpu_plain{s}.json")["row"]
    assert torch.equal(x[0],torch.tensor(reference["path"][0]["material"],dtype=x.dtype))
    if method=='plain':
        # Reuse delivered city material, never select best_service.
        final=reference["path"][-1]
        y=torch.tensor([final["material"]],dtype=x.dtype)
        met=metric(g,a,y)
        assert abs(met["J"]-final["total"])<1.e-8 and met["ok"]==final["service"]
        r=dict(start=reference["path"][0]["nom_max_deficit"],start_J=reference["path"][0]["total"],
               material=abs(float(y.sum())-1),seconds=reference["timing"]["median_ms"]/1000.,
               calls=reference["calls"]["total_calls"],empty=reference["calls"]["other_calls"],
               admm=0,failure=None,**met)
    else:
        r,y=one(m,method,g,x,None,x,a)
    assert abs(r["start_J"]-reference["path"][0]["total"])<1.e-8
    return r|dict(task="city",size=name,head=-1,key=name,graph=batch_fingerprint(g),
                  init=sha256_tensors({"start":x})),y


def synthetic(m,method,s,split,h):
    folder=Path("test")
    assert sha256_file(folder/"seal.json")==PANEL
    keys=t.read(folder/"seal.json")[split]["keys"]
    for j in range(0,len(keys),8):
        tasks=comp.inputs(split,h,j,True,folder=folder)
        for tag,(old,g,x0,x,_) in tasks.items():
            for i in range(8):
                sl=slice(i,i+1)
                sub=g.slice(sl)
                r,y=one(m,method,sub,x[sl],old.slice(sl) if old is not None else None,x0[sl],t.ADAPTER)
                yield r|dict(task=tag,size=split.split("_")[-1],head=h,key=keys[j+i],
                             graph=batch_fingerprint(sub),init=sha256_tensors({"start":x[sl]})),y


def main():
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument("method",choices=METHODS)
    parser.add_argument("seed",type=int,choices=(0,1))
    parser.add_argument("part",choices=("id","ood","normal_id","normal_ood","city","check"))
    args=parser.parse_args()
    method,s=args.method,args.seed
    enable_strict_determinism(3+100*s)
    m,digest=lock(method,s)
    if args.part=="check":
        n,r,plan=t.init("pi",s,"cpu")[1:]
        for j in [0,385,609]:
            _,g,x=list(t.inputs(plan[j],n,r,"cpu"))[0]
            row,_=one(m,method,g.slice(slice(0,1)),x[:1],None,x[:1],t.ADAPTER)
            assert row["failure"] is None and row["calls"]>=1
        print("check",method,s,digest)
        return
    out=Path("eval")/f"{method}{s}_{args.part}"
    out.parent.mkdir(exist_ok=True)
    if out.with_suffix(".json").exists():
        item=t.read(out.with_suffix(".json"))
        assert item['weights']==digest and item["code"]==sha256_file(__file__)
        return
    if args.part=="city":
        assert all((Path("eval")/f"{m}{j}_{k}.json").exists()
            for m in METHODS for j in (0,1) for k in ("id","ood","normal_id","normal_ood"))
        rows=[city(m,method,s,name) for name in CITIES]
    else:
        rows=[pair for h in (0,1) for pair in synthetic(m,method,s,args.part,h)]
    pt=out.with_suffix(".pt")
    torch.save([y for _,y in rows],pt)
    _write_json(out.with_suffix(".json"),dict(method=method,seed=s,weights=digest,code=sha256_file(__file__),
                designs=sha256_file(pt),panel=PANEL,records=[r for r,_ in rows]))
    print(method,s,args.part,len(rows),sum(r["ok"] for r,_ in rows))


if __name__=="__main__":
    main()

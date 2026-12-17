"""Frozen E12 comparison on new topologies and prior synthetic panels only."""
from pathlib import Path
import json
import sys

import torch

import train_competition as train
from evaluate_demand_release import TOL,score,load_panels
from src.hanoi_hydraulics import WaterNetworkBatch,track_gga_calls
from summarize_genfp_water_d2 import read,digest


a=train.a
DEST=Path("eval")
ARMS=("w1","plain","replay","path","gain","avg","unit_gain")
JOBS=[(s,h,j) for s,n in (("id",24),("ood",16),("normal_id",24),("normal_ood",16))
      for h in (0,1) for j in range(0,n,8)]


def lock():
    models={}
    for seed in (0,1):
        prior=read(Path(f"prior/out/plain{seed}/manifest.json"))
        schedule=None
        for arm in ARMS[:5]:
            m=train.build(arm,seed)
            if arm!="w1":
                root=Path("prior" if arm=="plain" else ".")/f"out/{arm}{seed}"
                meta=read(root/"manifest.json")
                assert meta["initial"]==a.sha256_tensors(m.state_dict())
                assert meta["arm"]==arm and meta["seed"]==seed
                assert digest(root/"e12.pt")==meta["sha"]
                if arm!="plain":
                    assert meta["shared"]==prior["initial"]
                    assert len(meta["history"])==12 and sum(r["updates"] for r in meta["history"])==192
                    for old,new in zip(prior["history"],meta["history"],strict=True):
                        assert old["order"]==new["order"] and old["task"]==new["task"]
                        assert sorted(new["replay"])==list(range(64))
                    current=[r["replay"] for r in meta["history"]]
                    assert schedule is None or current==schedule
                    schedule=current
                m.load_state_dict(torch.load(root/"e12.pt",weights_only=True))
            models[arm+str(seed)]=m.eval()
    return models


def fingerprint(models):
    return {k:a.sha256_tensors(m.state_dict()) for k,m in models.items()}


def inputs(split,head,j,independent,*,folder=Path("independent")):
    ids=torch.arange(j,j+8)
    normal=split.startswith("normal")
    if independent:
        path=folder/f"{split}.pt"
        assert read(folder/"seal.json")[split]["sha"]==digest(path)
        block=torch.load(path,weights_only=True)["blocks"][head]
        graph=WaterNetworkBatch(**block["graph"])
    elif normal:
        graph=load_panels(Path("fresh.pt"),"cpu")[0][split.split("_")[1]][head]
    else:
        block=a.blocks(split)[head]
    if normal:
        return {"nominal":(*train.nominal(graph,ids),None)}
    cases={}
    for task in ("tight","wide"):
        batch=a.case(block,ids,task)
        g=batch[1]
        proof,_=score(g,a.ADAPTER.coordinates(g),block["w"][ids])
        assert (proof<=TOL).all()
        cases[task]=(*batch,block["critical"][ids] if task=="tight" else None)
    return cases


@torch.no_grad()
def calibrate(seed,model):
    all_values=[]
    for h in (0,1):
        for j in (0,8):
            for batch in inputs("val",h,j,False).values():
                _,alpha,_=train.steps(model,"gain",*batch[:4])
                all_values.append(alpha)
    path=torch.cat(all_values)
    assert path.shape==(64,15)
    summary=dict(seed=seed,model=a.sha256_tensors(model.state_dict()),val=digest(Path("val.pt")),
                 profile=path.mean(0).tolist(),sd=path.std(0).tolist())
    (DEST/f"schedule{seed}.json").write_text(json.dumps(summary))


@torch.no_grad()
def evaluate(m,arm,batch,schedule,*,trace_sink=None):
    old,g,x0,x,critical=batch
    with track_gga_calls() as calls:
        traj,alpha,_=train.steps(m,arm,old,g,x0,x,schedule=schedule)
    count=15+5*int(old is not None)
    probe=m.bind_graph(g,a.prepare_topology(g)).reads_load_probe
    assert calls.nominal_calls==count and calls.other_calls==count*int(probe) and calls.n1_calls==0
    assert ((alpha>0)&(alpha<2)).all()
    c=a.ADAPTER.coordinates(g)
    trace=[score(g,c,y) for y in traj]
    if trace_sink is not None:
        trace_sink(traj,trace)
    raw=a.water_score(traj[-1],c,g,a.ADAPTER)
    torch.testing.assert_close(raw["nom_max_deficit"],trace[-1][0].amax(1))
    torch.testing.assert_close(raw["nom_diss_kw"],trace[-1][1])
    deficits=torch.stack([r[0] for r in trace])
    depth=deficits.amax(-1)
    at_risk=deficits[0]>TOL
    new=(deficits[1:]>TOL)&~at_risk
    moved=torch.stack([a.tv(y,z) for y,z in zip(traj[:-1],traj[1:],strict=True)])
    rows=[]
    for i in range(len(x)):
        clean=not bool(new[:,i].any())
        ok=bool(depth[-1,i]<=TOL)
        good=(depth[1:,i]<=TOL).nonzero().flatten()
        rows.append(dict(start=float(depth[0,i]),first=bool(depth[1,i]<=TOL),ok=ok,
            first_service=int(good[0]+1) if len(good) else None,relost=bool(len(good) and not ok),
            best=float(depth[1:,i].min()),final_gap=float(depth[-1,i]),area=float(depth[1:,i].sum()),
            new=not clean,clean=ok and clean,final_new=bool(new[-1,i].any()),
            target=bool(((deficits[-1,i]<=TOL)|~at_risk[i]).all()),
            tight_lost=bool((new[:,i]&critical[i]).any()) if critical is not None else False,
            first_tv=float(moved[0,i]),total_tv=float(moved[:,i].sum()),net=float(a.tv(x,traj[-1])[i]),
            first_alpha=float(alpha[i,0]),alpha=alpha[i].tolist(),moves=moved[:,i].tolist(),
            diss=float(trace[-1][1][i]),obj=float(raw["nom_obj"][i]),
            path=depth[:,i].tolist(),final=traj[-1][i].tolist()))
    return rows


@torch.no_grad()
def run(shard):
    torch.set_num_threads(1)
    a.enable_strict_determinism(0)
    models=lock()
    initial=fingerprint(models)
    if shard<0:
        seed=-shard-1
        calibrate(seed,models[f"gain{seed}"])
        assert fingerprint(models)==initial
        print("calibrated",seed)
        return
    independent=shard<len(JOBS)
    idx=shard%len(JOBS)
    split,head,j=JOBS[idx]
    cases=inputs(split,head,j,independent)
    outputs={}
    if not independent:
        old=read(Path(f"prior/eval/{idx+4}.json"))
        assert old["head"]==head and old["j"]==j and old["split"]==split.replace("normal","fresh")
    for task,batch in cases.items():
        cell={}
        for seed in (0,1):
            s=str(seed)
            avg=read(DEST/f"schedule{s}.json")
            assert avg["model"]==initial["gain"+s] and avg["val"]==digest(Path("val.pt"))
            for arm in (ARMS if independent else ARMS[:5]):
                key=("gain" if arm in ("avg","unit_gain") else arm)+s
                fixed=avg["profile"] if arm=="avg" else [1.]*15 if arm=="unit_gain" else None
                rows=evaluate(models[key],arm,batch,fixed)
                if not independent and arm in ("w1","plain"):
                    ref=old["result"][task][("frozen" if arm=="w1" else arm)+s]
                    for new,original in zip(rows,ref,strict=True):
                        assert all(new[k]==original[k] for k in ("first","new","ok","target"))
                        torch.testing.assert_close(torch.tensor(new["final"],dtype=torch.double),
                            torch.tensor(original["final"],dtype=torch.double),atol=1e-11,rtol=1e-10)
                cell[arm+s]=rows
        outputs[task]=cell
    assert fingerprint(models)==initial
    result=dict(shard=shard,independent=independent,split=split,head=head,j=j,weights=initial,outputs=outputs)
    (DEST/f"{shard}.json").write_text(json.dumps(result,allow_nan=False))
    print("verified",shard)


if __name__=="__main__":
    run(int(sys.argv[1]))

"""X4 fixed-budget jobs. The synthetic scorer requires the final seal of all admitted cells."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import torch

from p2_factors import (ARMS,SEEDS,OUT,X3,STAGES,read,save,sha,state,plan,head,Frozen,reference,
                        rollout,loss,count,check_ledger)
from p2_factors_gate import checked


def stamp():
    return dict(gate=checked(),fit=sha(Path(__file__)),torch=str(torch.__version__))


def controls():
    meta=read(OUT/"prefix.json")
    assert meta["stamp"]==stamp()
    return meta


def label(stage,arm,seed):
    assert stage in STAGES and arm in ARMS and seed in SEEDS
    return f"{stage}_{arm}{seed}"


def stats(rows,ok,seen):
    theta=torch.stack([r["theta"].detach() for r in rows])
    occ=torch.zeros_like(ok[0]) if seen is None else seen.any(1)
    return dict(mean=theta.mean().item(),lo=theta.min().item(),hi=theta.max().item(),
                intact=theta[0,~occ].sum().item(),intact_n=int((~occ).sum()),
                damaged=theta[:,occ].sum().item(),damaged_n=int(occ.sum())*15,
                mass=max(v["err"].max().item() for v in rows))


def check_run(lock,stage,arm,seed):
    path=OUT/label(stage,arm,seed)
    r=read(path/"done.json")
    assert (r["stage"],r["arm"],r["seed"])==(stage,arm,seed)
    assert r["stamp"]==lock and r["solves"]==24576
    assert r["history"]==sha(path/"history.json") and r["weight"]==sha(path/"e24.pt")
    assert r["backbone"]==reference(arm,seed)["backbone"]
    h=head(seed)
    assert state(h.state_dict())==r["initial"]
    h.load_state_dict(torch.load(path/"e24.pt",weights_only=True))
    assert r["initial"]!=state(h.state_dict())==r["state"]
    return r,h.eval().requires_grad_(False)


def execute(job):
    stage,arm,seed,limit=job
    torch.set_num_threads(1)
    lock=stamp()
    key=label(stage,arm,seed)
    path=OUT/key
    path.mkdir(exist_ok=True)
    if (path/"done.json").exists():
        return key,check_run(lock,stage,arm,seed)[0]
    if limit==192:
        control=controls()
        if stage=="o":
            assert control["replicate"]
        if stage in ("t","pt"):
            proof=read(OUT/"admission.json")
            assert proof["admit"] and proof["fit"]==lock
    uq,rule=STAGES[stage]
    m=Frozen(seed)
    h=head(seed)
    initial=state(h.state_dict())
    backbone=state(m.state_dict())
    opt=torch.optim.AdamW(h.parameters(),lr=.005,weight_decay=.0001)
    checkpoint=path/"progress.pt"
    log=[]
    if checkpoint.exists():
        prior=torch.load(checkpoint,weights_only=True)
        assert (prior["stamp"],prior["initial"],prior["tag"])==(lock,initial,key)
        h.load_state_dict(prior["model"])
        opt.load_state_dict(prior["opt"])
        log=prior["log"]
    oldlog=read(X3/f"{arm}{seed}/history.json")
    for meta,g,occ in plan(seed):
        i=meta["step"]
        if i>=limit:
            break
        if i<len(log):
            assert all(log[i][k]==v for k,v in meta.items())
            continue
        assert i==len(log)
        tic=perf_counter()
        opt.param_groups[0]["lr"]=meta["lr"]
        opt.zero_grad(set_to_none=True)
        with count() as costs:
            e,p,ok,rows,_=rollout(m,h,arm,g,occ,uq)
            value=loss(e,p,rule).mean()
            value.backward()
        check_ledger(costs,8)
        assert all(v.grad is not None for v in h.parameters()) and all(v.grad is None for v in m.parameters())
        info=stats(rows,ok,occ)
        gn=torch.nn.utils.clip_grad_norm_(h.parameters(),1.,error_if_nonfinite=True).item()
        if i==0:
            assert info["hi"]==info["lo"]==.5 and gn>0 and not h.object[0].weight.grad.any()
            assert abs(e.mean().item()-oldlog[i]["eff"])<1.e-9
            assert abs(p.mean().item()-oldlog[i]["gap"])<1.e-9
            if stage=="o":
                assert abs(gn-oldlog[i]["grad"])<1.e-6 and abs(value.item()-oldlog[i]["loss"])<1.e-8
        opt.step()
        assert all(torch.isfinite(v).all() for v in h.parameters())
        log.append(dict(**meta,stats=info,loss=value.item(),eff=e.mean().item(),gap=p.mean().item(),
                ok=int(ok[-1].sum()),grad=gn,first=h.object[0].weight.grad.norm().item(),
                peak=costs["peak_mass"],systems=costs["all_systems"],seconds=perf_counter()-tic))
        if (i+1)%8==0:
            assert state(m.state_dict())==backbone
            tmp=path/"pending.pt"
            torch.save(dict(model=h.state_dict(),opt=opt.state_dict(),initial=initial,stamp=lock,tag=key,log=log),tmp)
            tmp.replace(checkpoint)
            save(path/"history.json",log)
            if (i+1)%32==0:
                print(key,"epoch",(i+1)//8,"s",round(sum(t["seconds"] for t in log),1),
                      "theta",round(sum(t["stats"]["mean"] for t in log[-8:])/8,4),
                      "clip",sum(t["grad"]>1 for t in log),flush=True)
    assert any(t["first"]>0 for t in log) and len(log)==limit
    if limit<192:
        delta={k:max(abs(a[k]-b[k]) for a,b in zip(log,oldlog)) for k in ("loss","grad","eff","gap","ok")}
        return key,dict(delta=delta,initial=initial,first={k:log[0][k]-oldlog[0][k] for k in ("loss","grad")},
                        drift=delta["loss"]>1.e-7 or delta["grad"]>1.e-5 or delta["ok"]>0)
    assert sum(t["damaged"] for t in log)==768 and stamp()==lock
    torch.save(h.state_dict(),path/"e24.pt")
    r=dict(arm=arm,stage=stage,seed=seed,rule=rule,uq=uq,initial=initial,backbone=backbone,
           state=state(h.state_dict()),weight=sha(path/"e24.pt"),history=sha(path/"history.json"),
           stamp=lock,solves=sum(r["systems"] for r in log),seconds=sum(r["seconds"] for r in log),
           peak=max(r["peak"] for r in log),clip=sum(r["grad"]>1 for r in log))
    save(path/"done.json",r)
    print("DONE",key,round(r["seconds"],1),r["clip"],flush=True)
    return key,check_run(lock,stage,arm,seed)[0]


def sweep(pool,stage,limit=192):
    return dict(pool.map(execute,[(stage,a,i,limit) for i in SEEDS for a in ARMS]))


def phase_p(pool):
    lock=stamp()
    if not (OUT/"prefix.json").exists():
        results=sweep(pool,"o",8)
        save(OUT/"prefix.json",dict(stamp=lock,results=results,replicate=any(v["drift"] for v in results.values())))
    print("PREFIX",controls()["results"],flush=True)
    runs=sweep(pool,"p")
    save(OUT/"power.json",dict(stamp=lock,runs=runs))
    print("P SEALED",sha(OUT/"power.json"),flush=True)
    if controls()["replicate"]:
        completed=sweep(pool,"o")
        save(OUT/"matched.json",dict(stamp=lock,runs=completed))


def seal():
    lock=stamp()
    proof=read(OUT/"admission.json")
    assert proof["fit"]==lock and proof["source"]==sha(OUT/"power.json")
    stages=(["o"] if controls()["replicate"] else [])+["p"]+(["t","pt"] if proof["admit"] else [])
    runs={}
    for i in SEEDS:
        seen=set()
        for stage in stages:
            for a in ARMS:
                r,_=check_run(lock,stage,a,i)
                key=label(stage,a,i)
                seen.add((r["initial"],r["backbone"]))
                log=read(OUT/key/"history.json")
                original=read(X3/f"{a}{i}/history.json")
                assert len(log)==len(original)==192
                assert all(all(x[k]==y[k] for k in ("ids","event","damaged","step","lr"))
                           for x,y in zip(log,original,strict=True))
                runs[key]=r
        assert len(seen)==1
    return dict(runs=runs,stages=stages,stamp=lock,proof=sha(OUT/"admission.json"),baseline=sha(OUT/"prefix.json"))


if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1]=="power":
        with ProcessPoolExecutor(max_workers=4) as pool:
            phase_p(pool)
    elif sys.argv[1]=="time":
        proof=read(OUT/"admission.json")
        assert proof["fit"]==stamp()
        if proof["admit"]:
            with ProcessPoolExecutor(max_workers=4) as pool:
                for stage in ("t","pt"):
                    sweep(pool,stage)
        save(OUT/"sealed.json",seal())
        print("SEALED",sha(OUT/"sealed.json"),flush=True)
    else:
        raise ValueError(sys.argv)

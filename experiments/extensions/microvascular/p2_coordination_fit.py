"""X9b paired head training, resumable by epoch. Never loads the external panels."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import os
from time import perf_counter
import torch

from p2_coordination import (OUT, X3, JOBS, MODES, new_state, plan, rollout, backward, state,
                             linear_trace, save, read, sha)
from p2_coordination_admit import stamp as e0_stamp,verify


def permit():
    receipt=OUT/"admit/receipt.json"
    status=read(receipt)
    assert status["approved"] and status["lock"]==e0_stamp()
    return dict(e0=sha(receipt),fit=sha(Path(__file__)),code=status["lock"])


def verified(key,mode,lock):
    folder=OUT/(mode+"_"+key)
    proof=read(folder/"done.json")
    assert proof["lock"]==lock and (proof["key"],proof["mode"])==(key,mode)
    assert sha(folder/"e24.pt")==proof["model"] and sha(folder/"history.json")==proof["history"]
    log=read(folder/"history.json")
    source=read(X3/key/"history.json")
    assert len(log)==len(source)==192 and sum(x["event_count"] for x in log)==768
    assert all(all(a[k]==b[k] for k in ("step","lr","ids","event","damaged"))
               for a,b in zip(log,source,strict=True))
    assert sum(r["ledger"]["all_systems"] for r in log)==24576==proof["solves"]
    assert all(r["ledger"]["adjoints"]==0 and r["mass"]<3.e-12 for r in log)
    m,h=new_state(key)
    assert state(m.state_dict())==proof["backbone"] and state(h.state_dict())==proof["initial"]
    h.load_state_dict(torch.load(folder/"e24.pt",map_location="cpu",weights_only=True))
    assert proof["weight"]==state(h.state_dict())!=proof["initial"]
    inactive={"old":16,"loss":16,"err":19,"gru":51}[mode]
    assert torch.count_nonzero(h.output.weight[:,inactive:])==0
    if inactive>16:
        assert torch.count_nonzero(h.output.weight[:,16:19])>0
    if inactive==51:
        assert torch.count_nonzero(h.output.weight[:,19:])>0
    return proof,m,h.requires_grad_(False).eval()


def train(job):
    torch.set_num_threads(1)
    key,mode=job
    seed=int(key[-1])
    tag=mode+"_"+key
    lock=permit()
    path=OUT/tag
    path.mkdir(exist_ok=True)
    if (path/"done.json").exists():
        return tag,verified(key,mode,lock)[0]
    witness=read(OUT/"admit"/(tag+".json"))
    m,net=new_state(key)
    assert witness["initial"]==state(net.state_dict()) and witness["backbone"]==state(m.state_dict())
    opt=torch.optim.AdamW(net.parameters(),lr=.005,weight_decay=.0001)
    resume=path/"progress.pt"
    history=[]
    if resume.exists():
        prev=torch.load(resume,map_location="cpu",weights_only=True)
        assert prev["lock"]==lock and prev["key"]==tag
        net.load_state_dict(prev["model"])
        opt.load_state_dict(prev["optimizer"])
        history=prev["history"]
        assert len(history)%8==0
    for meta,g,occ in plan(seed):
        step=meta["step"]
        if step<len(history):
            assert all(history[step][k]==v for k,v in meta.items())
            continue
        assert step==len(history)
        start=perf_counter()
        opt.param_groups[0]["lr"]=meta["lr"]
        opt.zero_grad(set_to_none=True)
        with linear_trace(net) as trace:
            run=rollout(m,net,mode,key[:-1],g,occ)
        grads=backward(net,run,trace)
        assert not any(v.grad is not None for v in m.parameters())
        theta=torch.stack([a["theta"].detach() for a in run["actions"]])
        live=occ.any(1) if occ is not None else torch.zeros_like(run["ok"][0])
        mass=float(torch.stack([a["mass_error"].detach() for a in run["actions"]]).max())
        assert mass<3.e-12
        if step==0:
            assert (theta==.5).all() and grads["per"][:,:-52].count_nonzero()==0
        opt.step()
        assert all(torch.isfinite(p).all() for p in net.parameters())
        def average(x):
            return float(x.detach().mean()) if x.numel() else None
        norm=grads["norm"]
        capped=grads["cap"].norm(dim=-1)
        history.append(dict(**meta,**run["info"],event_count=int(live.sum()),mass=mass,
             seconds=perf_counter()-start,loss=average(run["loss"]),power=average(run["ell"]),
             rho=average(run["rho"]),low=float(theta.min()),high=float(theta.max()),theta=average(theta),
             start=average(theta[0,~live]),injured=average(theta[:,live]),last=average(theta[-1]),
             ok=int(run["ok"][-1].sum()),gradient=float(grads["cap"].mean(0).norm()),
             raw=float(norm.max()/norm.sum().clamp_min(1.e-14)),
             clipped=float(capped.max()/capped.sum().clamp_min(1.e-14)),clips=int((norm>1.).sum()),
             err_norm=float(net.output.weight.detach()[0,16:19].norm()),
             gru_norm=float(net.output.weight.detach()[0,19:].norm())))
        del run,trace,grads
        if len(history)%8==0:
            assert state(m.state_dict())==witness["backbone"]
            tmp=path/"pending.pt"
            torch.save(dict(lock=lock,key=tag,model=net.state_dict(),optimizer=opt.state_dict(),
                            history=history),tmp)
            tmp.replace(resume)
            save(path/"history.json",history)
            if len(history)%32==0:
                print(tag,len(history)//8,round(sum(h["seconds"] for h in history),1),flush=True)
    assert len(history)==192 and state(m.state_dict())==witness["backbone"]
    target=path/"e24.pt"
    torch.save(net.state_dict(),target)
    proof=dict(key=key,mode=mode,lock=lock,initial=witness["initial"],backbone=state(m.state_dict()),
          history=sha(path/"history.json"),weight=state(net.state_dict()),model=sha(target),
          seconds=sum(h["seconds"] for h in history),solves=sum(h["ledger"]["all_systems"] for h in history),
          corrections=sum(len(h["fixes"]) for h in history),clips=sum(h["clips"] for h in history))
    save(path/"done.json",proof)
    print("FROZEN",tag,proof["seconds"],flush=True)
    return tag,verified(key,mode,lock)[0]


if __name__=="__main__":
    with (OUT/"fit.log").open("ab") as fp:
        os.dup2(fp.fileno(),1)
        os.dup2(fp.fileno(),2)
    torch.set_num_threads(1)
    proof=read(OUT/"admit/receipt.json")
    assert proof==verify() and proof["approved"]
    lock=permit()
    assert not (OUT/"sealed.json").exists()
    jobs=[(key,mode) for key in JOBS for mode in MODES]
    with ProcessPoolExecutor(max_workers=int(sys.argv[1])) as pool:
        finished=dict(pool.map(train,jobs))
    assert len(finished)==16 and lock==permit()
    save(OUT/"sealed.json",dict(lock=lock,experiments=finished))
    print("SEALED",sha(OUT/"sealed.json"),flush=True)

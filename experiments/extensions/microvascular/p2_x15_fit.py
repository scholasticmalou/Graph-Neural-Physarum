"""Three paired controller fits (two seeds) from X12, with checkpoints after each training epoch."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from p2_x15_model import (ROOT, ARMS, Policy, prev, batches, torch, sha, read, save, grad,
                          state, stack, Path)
from p2_x15_gate import lock

TRAIN=ROOT/"fit"


def stamp():
    path=ROOT/"gate.json"
    assert read(path)["lock"]==lock()
    return dict(gate=sha(path),code=sha(Path(__file__)),model=lock())


def load(arm,seed):
    folder=TRAIN/f"{arm}{seed}"
    meta=read(folder/"done.json")
    assert meta["stamp"]==stamp()
    assert meta["history"]==sha(folder/"history.json") and meta["model"]==sha(folder/"e24.pt")
    m=Policy(arm,seed)
    assert state(m.direction.state_dict())==meta["frozen"]
    assert state(m.head.state_dict())==meta["init"]
    m.head.load_state_dict(torch.load(folder/"e24.pt",weights_only=True,map_location="cpu"))
    assert state(m.head.state_dict())==meta["head"]!=meta["init"]
    return m.requires_grad_(False).eval()


def worker(job):
    torch.set_num_threads(1)
    arm,seed=job
    name=f"{arm}{seed}"
    m=Policy(arm,seed)
    receipt=dict(stamp=stamp(),arm=arm,seed=seed,init=state(m.head.state_dict()),
                 frozen=state(m.direction.state_dict()))
    folder=TRAIN/name
    folder.mkdir(exist_ok=True)
    done=folder/"done.json"
    if done.exists():
        load(arm,seed)
        return name,sha(done)
    opt=torch.optim.AdamW(m.head.parameters(),lr=.005,weight_decay=1.e-4)
    checkpoint=folder/"resume.pt"
    log=[]
    if checkpoint.exists():
        resume=torch.load(checkpoint,weights_only=True,map_location="cpu")
        assert resume["receipt"]==receipt
        m.head.load_state_dict(resume["head"])
        opt.load_state_dict(resume["opt"])
        log=resume["log"]
    ref=read(prev.TRAIN/f"l_path{seed}"/"history.json")
    for info,g,mask in batches(seed):
        step=info["step"]
        assert all(ref[step][k]==v for k,v in info.items())
        if step<len(log):
            assert all(log[step][k]==v for k,v in info.items())
            continue
        assert step==len(log)
        opt.param_groups[0]["lr"]=info["lr"]
        opt.zero_grad(set_to_none=True)
        start=perf_counter()
        r=m(g,mask)
        alpha=stack(r,"alpha").detach()
        radius=stack(r,"radius").detach()
        if arm=="fixed":
            assert float(radius.max()-radius.min())<1.e-12
        extra={}
        if step==0:
            assert (alpha==.5).all() if arm=="ratio10" else (radius==.01).all()
            signs=torch.autograd.grad(r["loss"].sum(),[x["alpha"] for x in r["actions"]],retain_graph=True)
            extra["e0"]=torch.stack(signs).tolist()
        d=grad(m,r)
        opt.step()
        assert all(torch.isfinite(w).all() for w in m.head.parameters())
        assert all(w.grad is None for w in m.direction.parameters())
        log.append(dict(**info,**d,**extra,seconds=perf_counter()-start,alpha=alpha.tolist(),radius=radius.tolist(),
            pressure=r["margin"].detach().tolist(),cost=r["info"]["ledger"],fixes=len(r["info"]["fixes"]),
            losses=r["loss"].detach().tolist(),planned=stack(r,"planned").detach().tolist(),
            move=stack(r,"move").detach().tolist()))
        del r
        if len(log)%8==0:
            tmp=folder/"checkpoint.tmp"
            torch.save(dict(receipt=receipt,log=log,head=m.head.state_dict(),opt=opt.state_dict()),tmp)
            tmp.replace(checkpoint)
            save(folder/"history.json",log)
            print(f"{name} E{len(log)//8} seconds={sum(v['seconds'] for v in log):.1f} "
                  f"alpha={float(alpha.mean()):.4f} loss={sum(log[-1]['losses'])/8:.5f}",flush=True)
    assert len(log)==192 and sum(v["cost"]["all_systems"] for v in log)==24576
    assert state(m.direction.state_dict())==receipt["frozen"]
    torch.save(m.head.state_dict(),folder/"e24.pt")
    save(done,dict(**receipt,head=state(m.head.state_dict()),history=sha(folder/"history.json"),
                   model=sha(folder/"e24.pt")))
    load(arm,seed)
    return name,sha(done)


if __name__=="__main__":
    torch.set_num_threads(1)
    guard=stamp()
    TRAIN.mkdir(exist_ok=True)
    assert not (TRAIN/"sealed.json").exists()
    with ProcessPoolExecutor(6) as pool:
        jobs=dict(pool.map(worker,[(k,s) for k in ARMS for s in range(2)]))
    for s in (0,1):
        paths=[TRAIN/f"{k}{s}" for k in ARMS]
        docs=[read(p/"done.json") for p in paths]
        for k in ("init","frozen"):
            assert len({v[k] for v in docs})==1
        z,x,y=[read(p/"history.json") for p in paths]
        assert all(all(r[k]==v[k] for k in ("lr","event","damaged","ids","step"))
                   for u in (x,z) for r,v in zip(u,y,strict=True))
        assert x[0]["e0"]==y[0]["e0"] and x[0]["alpha"]==y[0]["alpha"]
    assert stamp()==guard
    save(TRAIN/"sealed.json",dict(jobs=jobs,lock=guard))
    print("SEALED",sha(TRAIN/"sealed.json"))

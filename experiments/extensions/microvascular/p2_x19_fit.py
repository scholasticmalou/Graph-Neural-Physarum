"""Freeze every parameter except the common 4-16-1 shift. Seal the four E24s together."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from p2_x19_model import (ROOT,X15,build,batches,torch,sha,read,save,grad,state,stack,Path,JOBS)
from p2_x19_gate import lock

TRAIN=ROOT/"fit"


def stamp():
    gate=ROOT/"gate.json"
    assert read(gate)["lock"]==lock()
    return dict(gate=sha(gate),code=sha(Path(__file__)),model=lock())


def load(arm,seed):
    folder=TRAIN/f"{arm}{seed}"
    meta=read(folder/"done.json")
    assert meta["stamp"]==stamp() and meta["model"]==sha(folder/"e24.pt")
    assert meta["history"]==sha(folder/"history.json")
    net=build(arm,seed)
    assert state(net.fixed.state_dict())==meta["frozen"] and state(net.head.state_dict())==meta["init"]
    params=torch.load(folder/"e24.pt",map_location="cpu",weights_only=True)
    assert any("dose" in k for k in params)==(arm=="anchor")
    net.load_state_dict(params,strict=True)
    net.audit_modules()
    assert state(net.head.state_dict())==meta["head"]!=meta["init"]
    assert state(net.fixed.state_dict())==meta["frozen"]
    return net.requires_grad_(False).eval()


def fit(job):
    torch.set_num_threads(1)
    arm,seed=job
    key=f"{arm}{seed}"
    net=build(arm,seed)
    parent=X15/"fit"/f"ratio10{seed}"
    assert sha(parent/"history.json")==read(parent/"done.json")["history"]
    ref=read(parent/"history.json")
    doc=dict(stamp=stamp(),arm=arm,seed=seed,init=state(net.head.state_dict()),
             frozen=state(net.fixed.state_dict()),parent=sha(parent/"done.json"))
    folder=TRAIN/key
    folder.mkdir(exist_ok=True)
    done=folder/"done.json"
    if done.exists():
        load(arm,seed)
        return key,sha(done)
    opt=torch.optim.AdamW(net.head.parameters(),lr=.005,weight_decay=1.e-4)
    checkpoint=folder/"resume.pt"
    log=[]
    if checkpoint.exists():
        restored=torch.load(checkpoint,weights_only=True,map_location="cpu")
        assert restored["doc"]==doc
        net.head.load_state_dict(restored["head"])
        opt.load_state_dict(restored["opt"])
        log=restored["log"]
    for info,g,mask in batches(seed):
        j=info["step"]
        assert all(ref[j][k]==v for k,v in info.items())
        if j<len(log):
            assert all(log[j][k]==v for k,v in info.items())
            continue
        assert j==len(log)
        opt.param_groups[0]["lr"]=info["lr"]
        opt.zero_grad(set_to_none=True)
        start=perf_counter()
        r=net(g,mask)
        norms=grad(net,r)
        if j==0:
            expected=read(ROOT/"gate.json")["checks"][key]["cpu"]["grad"]
            assert abs(norms["net_norm"]-expected["net_norm"])<1.e-8
        opt.step()
        assert all(torch.isfinite(w).all() for w in net.head.parameters())
        assert all(w.grad is None for w in net.fixed.parameters())
        stats={k:stack(r,k).detach().tolist() for k in ("shift","alpha","theta","price","planned","move")}
        log.append(dict(**info,**norms,**stats,seconds=perf_counter()-start,
            pressure=r["margin"].detach().tolist(),cost=r["info"]["ledger"],
            fixes=len(r["info"]["fixes"]),losses=r["loss"].detach().tolist()))
        del r
        if len(log)%8==0:
            temp=folder/"checkpoint.tmp"
            torch.save(dict(doc=doc,log=log,head=net.head.state_dict(),opt=opt.state_dict()),temp)
            temp.replace(checkpoint)
            save(folder/"history.json",log)
            part=log[-8:]
            mean=lambda k:sum(torch.tensor(z[k],dtype=torch.double).mean().item() for z in part)/8
            print(f"{key} E{len(log)//8} total={sum(z['seconds'] for z in log):.1f} "
                  f"loss={mean('losses'):.5f} theta={mean('theta'):.4f} alpha={mean('alpha'):.4f} "
                  f"shift={mean('shift'):.4f} clips={sum(z['clips'] for z in part)}",flush=True)
    assert len(log)==192 and sum(z["cost"]["all_systems"] for z in log)==24576
    assert state(net.fixed.state_dict())==doc["frozen"]
    torch.save(net.state_dict(),folder/"e24.pt")
    save(done,dict(**doc,model=sha(folder/"e24.pt"),head=state(net.head.state_dict()),
                   history=sha(folder/"history.json")))
    load(arm,seed)
    return key,sha(done)


if __name__=="__main__":
    torch.set_num_threads(1)
    guard=stamp()
    TRAIN.mkdir(exist_ok=True)
    assert not (TRAIN/"sealed.json").exists()
    with ProcessPoolExecutor(4) as pool:
        jobs=dict(pool.map(fit,JOBS))
    assert stamp()==guard and len(jobs)==4
    save(TRAIN/"sealed.json",dict(jobs=jobs,lock=guard))
    print("SEALED",sha(TRAIN/"sealed.json"),flush=True)

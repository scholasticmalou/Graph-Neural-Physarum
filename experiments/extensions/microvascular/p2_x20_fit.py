"""One pair of E24 fits with original batches. Record full-horizon logit gradients."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from p2_x20_model import (ROOT,X19,Direct,batches,torch,sha,read,save,grad,state,stack,Path)
from p2_x20_gate import lock

TRAIN=ROOT/"fit"


def stamp():
    gate=ROOT/"gate.json"
    assert read(gate)["lock"]==lock()
    return dict(gate=sha(gate),code=sha(Path(__file__)),model=lock())


def load(seed):
    folder=TRAIN/f"direct{seed}"
    meta=read(folder/"done.json")
    assert meta["stamp"]==stamp() and meta["model"]==sha(folder/"e24.pt")
    assert meta["history"]==sha(folder/"history.json")
    net=Direct(seed)
    assert state(net.fixed.state_dict())==meta["frozen"] and state(net.head.state_dict())==meta["init"]
    params=torch.load(folder/"e24.pt",map_location="cpu",weights_only=True)
    assert not any("dose" in k for k in params)
    net.load_state_dict(params,strict=True)
    net.audit_modules()
    assert state(net.head.state_dict())==meta["head"]!=meta["init"]
    assert state(net.fixed.state_dict())==meta["frozen"]
    return net.requires_grad_(False).eval()


def fit(seed):
    torch.set_num_threads(1)
    key=f"direct{seed}"
    net=Direct(seed)
    parent=X19/"fit"/f"bare{seed}"
    assert sha(parent/"history.json")==read(parent/"done.json")["history"]
    ref=read(parent/"history.json")
    doc=dict(stamp=stamp(),seed=seed,init=state(net.head.state_dict()),
             frozen=state(net.fixed.state_dict()),parent=sha(parent/"done.json"))
    folder=TRAIN/key
    folder.mkdir(exist_ok=True)
    done=folder/"done.json"
    if done.exists():
        load(seed)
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
        for a in r["actions"]:
            a["eta"].retain_grad()
        norms=grad(net,r)
        slopes=torch.stack([a["eta"].grad for a in r["actions"]])
        assert slopes.isfinite().all()
        del a
        if j==0:
            expected=read(ROOT/"gate.json")["checks"][str(seed)]["cpu"]["grad"]
            assert abs(norms["net_norm"]-expected["net_norm"])<1.e-8
        opt.step()
        assert all(torch.isfinite(w).all() for w in net.head.parameters())
        assert all(w.grad is None for w in net.fixed.parameters())
        stats={k:stack(r,k).detach().tolist() for k in ("eta","alpha","theta","planned","move")}
        log.append(dict(**info,slopes=slopes.tolist(),**norms,**stats,seconds=perf_counter()-start,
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
                  f"eta={mean('eta'):.4f} clips={sum(z['clips'] for z in part)}",flush=True)
    assert len(log)==192 and sum(z["cost"]["all_systems"] for z in log)==24576
    assert state(net.fixed.state_dict())==doc["frozen"]
    torch.save(net.state_dict(),folder/"e24.pt")
    save(done,dict(**doc,model=sha(folder/"e24.pt"),head=state(net.head.state_dict()),
                   history=sha(folder/"history.json")))
    load(seed)
    return key,sha(done)


if __name__=="__main__":
    torch.set_num_threads(1)
    guard=stamp()
    TRAIN.mkdir(exist_ok=True)
    assert not (TRAIN/"sealed.json").exists()
    with ProcessPoolExecutor(2) as pool:
        jobs=dict(pool.map(fit,(0,1)))
    assert stamp()==guard and len(jobs)==2
    save(TRAIN/"sealed.json",dict(jobs=jobs,lock=guard))
    print("SEALED",sha(TRAIN/"sealed.json"),flush=True)

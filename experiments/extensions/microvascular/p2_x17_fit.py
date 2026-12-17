"""One two-seed X17 fit. No epoch or configuration selection."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from p2_x17_model import (ROOT,X15,Single,batches,torch,sha,read,save,grad,state,stack,Path)
from p2_x17_gate import lock

TRAIN=ROOT/"fit"


def stamp():
    gate=ROOT/"gate.json"
    assert read(gate)["lock"]==lock()
    return dict(gate=sha(gate),code=sha(Path(__file__)),model=lock())


def load(seed):
    folder=TRAIN/f"price{seed}"
    meta=read(folder/"done.json")
    assert meta["stamp"]==stamp()
    assert meta["history"]==sha(folder/"history.json") and meta["model"]==sha(folder/"e24.pt")
    m=Single(seed)
    assert state(m.base.state_dict())==meta["frozen"] and state(m.head.state_dict())==meta["init"]
    m.head.load_state_dict(torch.load(folder/"e24.pt",weights_only=True,map_location="cpu"))
    assert state(m.head.state_dict())==meta["head"]!=meta["init"]
    return m.requires_grad_(False).eval()


def worker(seed):
    torch.set_num_threads(1)
    key=f"price{seed}"
    net=Single(seed)
    parent=X15/"fit"/f"ratio10{seed}"
    assert sha(parent/"history.json")==read(parent/"done.json")["history"]
    ref=read(parent/"history.json")
    doc=dict(stamp=stamp(),seed=seed,init=state(net.head.state_dict()),
             frozen=state(net.base.state_dict()),parent=sha(parent/"done.json"))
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
        restore=torch.load(checkpoint,weights_only=True,map_location="cpu")
        assert restore["doc"]==doc
        net.head.load_state_dict(restore["head"])
        opt.load_state_dict(restore["opt"])
        log=restore["log"]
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
        if not j:
            expected=read(ROOT/"gate.json")["checks"][str(seed)]["cpu"]["grad"]
            assert abs(norms["net_norm"]-expected["net_norm"])<1.e-8
        for k,part in net.head.items():
            norms[k+"_norm"]=float(torch.cat([p.grad.flatten() for p in part.parameters()]).norm())
        opt.step()
        assert all(torch.isfinite(w).all() for w in net.head.parameters())
        assert all(w.grad is None for w in net.base.parameters())
        stats={k:stack(r,k).detach().tolist() for k in ("alpha","theta","price","planned","move")}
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
                  f"clips={sum(z['clips'] for z in part)}",flush=True)
    assert len(log)==192 and sum(z["cost"]["all_systems"] for z in log)==24576
    assert state(net.base.state_dict())==doc["frozen"]
    torch.save(net.head.state_dict(),folder/"e24.pt")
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
        jobs=dict(pool.map(worker,(0,1)))
    assert stamp()==guard and len(jobs)==2
    save(TRAIN/"sealed.json",dict(jobs=jobs,lock=guard))
    print("SEALED",sha(TRAIN/"sealed.json"),flush=True)

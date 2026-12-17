"""Paired synthetic-only X12. Seal every E24 state before evaluation."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from p2_x12_data import ROOT, batches, ARMS, torch, np, state, read, sha, save, Path
from p2_x12_gate import lock, derivatives
from p2_x12_model import Dual

TRAIN=ROOT/"fit"


def stamp():
    path=ROOT/"gate.json"
    assert read(path)["lock"]==lock()
    return dict(trainer=sha(Path(__file__)),gate=sha(path),programs=lock())


def load(arm,seed):
    folder=TRAIN/f"{arm}{seed}"
    expected=read(folder/"done.json")
    assert expected["stamp"]==stamp()
    assert sha(folder/"history.json")==expected["history"]
    assert sha(folder/"e24.pt")==expected["file"]
    net=Dual(arm,seed)
    assert expected["dose"]==state(net.dose.state_dict())
    assert expected["start"]==state(net.state_dict())
    net.load_state_dict(torch.load(folder/"e24.pt",weights_only=True,map_location="cpu"))
    assert state(net.state_dict())==expected["state"]!=expected["start"]
    assert expected["dose"]==state(net.dose.state_dict())
    assert (state(net.base.state_dict())!=expected["backbone"])==net.live
    return net.requires_grad_(False).eval()


def train(job):
    torch.set_num_threads(1)
    arm,seed=job
    name=f"{arm}{seed}"
    net=Dual(arm,seed)
    contract=dict(stamp=stamp(),start=state(net.state_dict()),dose=state(net.dose.state_dict()),
                  backbone=state(net.base.state_dict()),arm=arm,seed=seed)
    folder=TRAIN/name
    folder.mkdir(exist_ok=True)
    done=folder/"done.json"
    if done.exists():
        load(arm,seed)
        return name,sha(done)
    parts=[]
    if net.coord is not None:
        parts.append(dict(params=list(net.coord.parameters()),multiplier=1.))
    if net.live:
        parts.append(dict(params=list(net.base.parameters()),multiplier=.05))
    opt=torch.optim.AdamW(parts,lr=.005,weight_decay=1.e-4)
    prior=folder/"resume.pt"
    log=[]
    if prior.exists():
        restored=torch.load(prior,weights_only=True,map_location="cpu")
        assert restored["contract"]==contract
        net.load_state_dict(restored["state"])
        opt.load_state_dict(restored["opt"])
        log=restored["log"]
    for info,g,mask in batches(seed):
        if info["step"]<len(log):
            assert all(log[info["step"]][k]==v for k,v in info.items())
            continue
        assert info["step"]==len(log)
        for group in opt.param_groups:
            group["lr"]=info["lr"]*group["multiplier"]
        start=perf_counter()
        opt.zero_grad(set_to_none=True)
        r=net(g,mask)
        d=derivatives(net,r)
        actions=r["actions"]
        distance=torch.stack([a["dist"].detach() for a in actions])
        if not log:
            assert not distance.any()
        opt.step()
        assert all(torch.isfinite(v).all() for v in net.parameters())
        assert all(v.grad is None for v in net.dose.parameters())
        log.append(dict(**info,**d,loss=float(r["loss"].detach().mean()),movement=float(distance.mean()),
                    active=float((distance>1.e-9).double().mean()),
                    final=int((r["margin"][-1]>=0).sum()),mass=float(max(a["mass"].detach().max() for a in actions)),
                    cost=r["ledger"],corrections=len(r["fixes"]),seconds=perf_counter()-start))
        del r,actions
        if len(log)%8==0:
            tmp=folder/"write.pt"
            torch.save(dict(contract=contract,state=net.state_dict(),opt=opt.state_dict(),log=log),tmp)
            tmp.replace(prior)
            save(folder/"history.json",log)
            print(name,len(log),sum(v["seconds"] for v in log),log[-1]["movement"],flush=True)
    assert len(log)==192 and sum(v["cost"]["all_systems"] for v in log)==24576
    assert net.coord is None or max(v["movement"] for v in log)>1.e-9
    target=folder/"e24.pt"
    torch.save(net.state_dict(),target)
    save(done,dict(**contract,file=sha(target),history=sha(folder/"history.json"),state=state(net.state_dict())))
    load(arm,seed)
    return name,sha(done)


if __name__=="__main__":
    assert not (TRAIN/"sealed.json").exists()
    torch.set_num_threads(1)
    gate=stamp()
    TRAIN.mkdir(exist_ok=True)
    jobs=[(name,s) for name in ARMS for s in (0,1)]
    with ProcessPoolExecutor(len(jobs)) as pool:
        records=dict(pool.map(train,jobs))
    assert gate==stamp()
    for s in ("0","1"):
        logs=[read(TRAIN/(name+s)/"history.json") for name in ARMS]
        assert all(all(a[k]==b[k] for k in ("step","ids","event","lr","damaged"))
                   for log in logs for a,b in zip(log,logs[0],strict=True))
    save(TRAIN/"sealed.json",dict(records=records,lock=gate))
    print("SEALED",sha(TRAIN/"sealed.json"),flush=True)

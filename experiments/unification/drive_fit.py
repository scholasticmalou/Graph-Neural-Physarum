"""Matched total vs separated reference fields. Save each epoch and seal terminal weights only."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
from time import perf_counter
from micro_drive import (HERE, TRAIN, initialize, pin, batch_plan, state, ARMS, train_data,
                         read, save, sha, torch, run)


def contract():
    gate = HERE/"gate.json"
    origin=pin()
    assert read(gate)["proof"]==origin
    return dict(gate=sha(gate),parent=origin)


def worker(job):
    arm,seed=job
    store=TRAIN/f"{arm}{seed}"
    store.mkdir(exist_ok=True)
    lock=contract()
    net,model=initialize(arm,seed)
    w=state(net.state_dict())
    assert read(HERE/"gate.json")["results"][str(seed)]["cpu"][arm]["weights"]==w
    opt=torch.optim.AdamW(model.parameters(),lr=.005,weight_decay=.0001)
    ckpt=store/"resume.pt"
    sig=dict(lock=lock,weights=w,arm=arm,seed=seed)
    hist=[]
    if ckpt.exists():
        prev=torch.load(ckpt,weights_only=True)
        assert prev["sig"]==sig
        opt.load_state_dict(prev["opt"])
        model.load_state_dict(prev["model"])
        hist=prev["log"]
    _,data,ids,price=train_data()
    for info in batch_plan(seed):
        j=info["step"]
        if j<len(hist):
            assert all(hist[j][k]==info[k] for k in info)
            continue
        start=perf_counter()
        g=data.slice(torch.tensor(info["ids"]))
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"]=info["lr"]
        r=run(net,model,g)
        loss=r["loss"].mean()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        assert all(torch.isfinite(p).all() for p in model.parameters())
        assert not any(p.grad is not None for p in net.parameters())
        hist.append(dict(**info,loss=loss.item(),ok=int(r["ok"][-1].sum()),
                         win=int((r["ok"][-1] & (r["ell"][-1]<-1.e-8)).sum()),
                         costs=r["info"], logpower=r["ell"][-1].detach().tolist(),
                         grad=norm.item(),max_change=float(r["peak_change"].max()),seconds=perf_counter()-start))
        del r,loss
        if (j+1)%8==0:
            assert w==state(net.state_dict())
            temp=store/"partial"
            torch.save(dict(sig=sig,model=model.state_dict(),opt=opt.state_dict(),log=hist),temp)
            temp.replace(ckpt)
            save(store/"history.json",hist)
            print(store.name,info["epoch"],sum(m["ok"] for m in hist[-8:]),
                  sum(m["win"] for m in hist[-8:]),round(sum(m["seconds"] for m in hist[-8:]),1),flush=True)
    assert len(hist)==192 and lock==contract()
    model_path=store/"e24.pt"
    if not model_path.exists():
        torch.save(model.state_dict(),model_path)
    assert state(torch.load(model_path,weights_only=True))==state(model.state_dict())
    record=store/"done.json"
    save(record,dict(**sig,train=ids,setup=price,model=sha(model_path),history=sha(store/"history.json")))
    return store.name,sha(record)


if __name__=="__main__":
    torch.set_num_threads(1)
    TRAIN.mkdir(exist_ok=True)
    lock=contract()
    assert not (TRAIN/"sealed.json").exists()
    jobs=[(a,i) for a in ARMS for i in (0,1)]
    with ProcessPoolExecutor(len(jobs)) as pool:
        result=dict(pool.map(worker,jobs))
    assert lock==contract() and len(result)==4
    save(TRAIN/"sealed.json",dict(lock=lock,files=result))
    print("SEALED",sha(TRAIN/"sealed.json"))

"""Paired E24 continuation, graph-by-graph clipping, resumable after each epoch."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from p2_adapt import (ARMS, HOME, JOBS, TRAIN, X22, lock, inherited, build, audit, step_grad,
                      optimizer, mode, fixed, group_state, batches, sha, state, read, save, torch,
                      stack, evaluate, rollout, require)


def training_lock():
    gate = HOME/"gate.json"
    rec = read(gate)
    assert rec["lock"]==lock() and set(rec["checks"])=={"0","1"}
    return dict(gate=sha(gate),model=rec["lock"],trainer=sha(HOME/"p2_adapt_fit.py"))


def origin(arm,seed,net):
    return dict(arm=arm,seed=seed,lock=training_lock(),start=state(net.state_dict()),
                fixed=fixed(net),parts=group_state(net,arm))


def load(arm,seed):
    root = TRAIN/f"{arm}{seed}"
    doc = read(root/"done.json")
    net = build(arm,seed)
    assert doc["source"]==origin(arm,seed,net)
    assert doc["history"]==sha(root/"history.json") and doc["hash"]==sha(root/"e24.pt")
    net.load_state_dict(torch.load(root/"e24.pt",weights_only=True,map_location="cpu"))
    assert state(net.state_dict())==doc["state"] and fixed(net)==doc["source"]["fixed"]
    assert doc["parts"]==group_state(net,arm) and all(v!=doc["source"]["parts"][k] for k,v in doc["parts"].items())
    # The old feedback is not an untrained X22 replay. Check fixed proposals separately.
    return net.eval().requires_grad_(False),mode(arm),False


def train(job):
    torch.set_num_threads(1)
    arm,seed = job
    name = f"{arm}{seed}"
    dest = TRAIN/name
    dest.mkdir(exist_ok=True)
    record = dest/"done.json"
    if record.exists():
        load(arm,seed)
        return name,sha(record)
    net = build(arm,seed)
    sig = origin(arm,seed,net)
    proof = read(HOME/"gate.json")["checks"][str(seed)]["cpu"][arm]
    assert proof["parent"]==sig["start"] and proof["groups"]==sig["parts"]
    opt = optimizer(net,arm)
    history = read(X22/f"fit/joint{seed}/history.json")
    resume = dest/"resume.pt"
    log = []
    if resume.exists():
        prev = torch.load(resume,map_location="cpu",weights_only=True)
        assert prev["origin"]==sig and len(prev["log"])%8==0
        net.load_state_dict(prev["state"],strict=True)
        opt.load_state_dict(prev["opt"])
        assert fixed(net)==sig["fixed"]
        log = prev["log"]
    for info,g,occ in batches(seed):
        j = info["step"]
        assert all(v==history[j][k] for k,v in info.items())
        if j<len(log):
            assert all(v==log[j][k] for k,v in info.items())
            continue
        assert j==len(log)
        for part in opt.param_groups:
            part["lr"]=info["lr"]*part["multiplier"]
        tic = perf_counter()
        opt.zero_grad(set_to_none=True)
        r = rollout(net,g,occ,mode(arm))
        gradients = step_grad(net,arm,r["loss"])
        if not j:
            for k,z in gradients.items():
                assert abs(z["norm"]-proof["grads"][k]["norm"])<1e-8
        opt.step()
        assert all(p.isfinite().all() for p in net.parameters())
        assert all(p.grad is None for p in net.parameters() if not p.requires_grad)
        log.append(dict(**info,gradients=gradients,seconds=perf_counter()-tic,
                        cost=r["info"]["ledger"],response=r["info"]["response"],fixes=r["info"]["fixes"],
                        losses=r["loss"].detach().tolist(),slack=r["margin"].detach().tolist(),
                        power=r["ell"].detach().tolist(),**{k:stack(r,k).detach().tolist()
                        for k in ("move","planned","theta","alpha")}))
        del r
        if len(log)%8==0:
            assert fixed(net)==sig["fixed"]
            tmp = dest/"checkpoint.partial"
            torch.save(dict(origin=sig,state=net.state_dict(),opt=opt.state_dict(),log=log),tmp)
            tmp.replace(resume)
            save(dest/"history.json",log)
            rows = log[-8:]
            loss = sum(sum(d["losses"]) for d in rows)/64
            print(name,len(log)//8,"loss %.5f seconds %.1f"%(loss,sum(d["seconds"] for d in rows)),flush=True)
    assert len(log)==192 and sum(r["cost"]["equilibria"] for r in log)==24576
    torch.save(net.state_dict(),dest/"e24.pt")
    save(record,dict(source=sig,hash=sha(dest/"e24.pt"),history=sha(dest/"history.json"),
                     parts=group_state(net,arm),state=state(net.state_dict())))
    load(arm,seed)
    return name,sha(record)


def signature():
    seal = TRAIN/"sealed.json"
    proof = read(seal)
    assert proof["lock"]==training_lock() and len(proof["jobs"])==len(JOBS)
    for name,digest in proof["jobs"].items():
        assert sha(TRAIN/name/"done.json")==digest
    return dict(lock=proof["lock"],seal=sha(seal))


def main():
    torch.set_num_threads(1)
    lock_id = training_lock()
    TRAIN.mkdir(exist_ok=True)
    if not (TRAIN/"sealed.json").exists():
        start = perf_counter()
        with ProcessPoolExecutor(len(JOBS)) as pool:
            completed = dict(pool.map(train,JOBS))
        assert len(completed)==len(JOBS) and lock_id==training_lock()
        save(TRAIN/"sealed.json",dict(lock=lock_id,jobs=completed,wall=perf_counter()-start))
    print("SEALED",signature()["seal"],flush=True)
    evaluate(HOME,ARMS,signature,load,workers=8)
    for arm,seed in JOBS:
        if not arm.endswith("_heads"):
            continue
        from p2_adapt import PANEL
        import numpy as np
        for part in ("small","D","N","event"):
            with np.load(PANEL/f"release/ref{seed}_{part}.npz") as origin_fields, \
                 np.load(HOME/f"release/{arm}{seed}_{part}.npz") as tuned:
                for k in origin_fields:
                    if k.endswith(("/initial_s","/initial_f")):
                        np.testing.assert_array_equal(origin_fields[k],tuned[k])
    print("FIXED PROPOSALS VERIFIED",flush=True)


if __name__=="__main__":
    main()

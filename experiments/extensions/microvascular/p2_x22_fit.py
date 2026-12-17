"""Two E24 fits, corresponding to the X20 jobs; no validation-based selection."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from p2_x22_model import (BASE, TRAIN, audit, initialize, blocks, capture, differentiate, frozen,
                          torch, stack, state, sha, lock, read, save, batches)


def training_lock():
    gate = BASE / "gate.json"
    proof = read(gate)
    assert proof["lock"] == lock() and set(proof["checks"]) == {"0","1"}
    return dict(gate=sha(gate), model=proof["lock"], code=sha(Path(__file__)))


def load(seed):
    net,_ = initialize(seed)
    home = TRAIN / f"joint{seed}"
    doc = read(home / "done.json")
    assert doc["stamp"] == training_lock() and doc["history"] == sha(home / "history.json")
    assert doc["model"] == sha(home / "e24.pt") and doc["init"]==state(net.state_dict())
    assert frozen(net) == doc["backbone"]
    net.load_state_dict(torch.load(home / "e24.pt", map_location="cpu", weights_only=True), strict=True)
    audit(net)
    assert frozen(net) == doc["backbone"]
    assert doc["head"] == state(net.head.state_dict()) != doc["quota0"]
    assert doc["execution"] == state(net.fixed["step"].state_dict()) != doc["step0"]
    assert doc["fixed_at_eval"] == state(net.fixed.state_dict())
    return net.requires_grad_(False).eval()


def run(seed):
    torch.set_num_threads(1)
    key = f"joint{seed}"
    net, reference = initialize(seed)
    doc = dict(seed=seed, stamp=training_lock(), init=state(net.state_dict()), backbone=frozen(net),
               quota0=state(net.head.state_dict()), step0=state(net.fixed["step"].state_dict()))
    home = TRAIN / key
    home.mkdir(exist_ok=True)
    done = home / "done.json"
    if done.exists():
        load(seed)
        return key, sha(done)
    a,b = blocks(net)
    opt = torch.optim.AdamW(a+b, lr=.005, weight_decay=.0001)
    checkpoint = home / "resume.pt"
    log = []
    if checkpoint.exists():
        old = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert old["doc"] == doc
        net.load_state_dict(old["state"],strict=True)
        opt.load_state_dict(old["optimizer"])
        log = old["log"]
        assert len(log)%8 == 0 and frozen(net) == doc["backbone"]
    for info, g, mask in batches(seed):
        j = info["step"]
        assert all(reference[j][k]==v for k,v in info.items())
        if j < len(log):
            assert all(log[j][k]==v for k,v in info.items())
            continue
        assert j==len(log)
        opt.param_groups[0]["lr"]=info["lr"]
        opt.zero_grad(set_to_none=True)
        tic = perf_counter()
        with capture(net) as tape:
            result = net(g,mask)
        for action in result["actions"]:
            action["eta"].retain_grad()
        grads = differentiate(net,result,tape)
        slopes = torch.stack([action["eta"].grad for action in result["actions"]])
        assert slopes.isfinite().all()
        if not j:
            expected = read(BASE / "gate.json")["checks"][str(seed)]["cpu"]["norms"]
            for block in ("quota","step"):
                assert abs(grads[block]["norm"] - expected[block]["norm"]) < 1e-8
            torch.testing.assert_close(slopes, slopes.new_tensor(reference[j]["slopes"]), atol=1e-8, rtol=1e-7)
        assert all(p.grad is None for p in net.parameters() if not p.requires_grad)
        opt.step()
        assert all(p.isfinite().all() for p in (*a,*b))
        values = {k:stack(result,k).detach().tolist() for k in ("eta","theta","alpha","planned","move")}
        log.append(dict(**info, **values, gradients=grads, slopes=slopes.tolist(), seconds=perf_counter()-tic,
                        cost=result["info"]["ledger"], fixes=len(result["info"]["fixes"]),
                        losses=result["loss"].detach().tolist(), pressure=result["margin"].detach().tolist()))
        del result, action, tape
        if len(log)%8 == 0:
            assert frozen(net) == doc["backbone"]
            tmp = home / "resume.tmp"
            torch.save(dict(doc=doc, state=net.state_dict(), optimizer=opt.state_dict(),log=log),tmp)
            tmp.replace(checkpoint)
            save(home / "history.json",log)
            def avg(k):
                return torch.tensor([r[k] for r in log[-8:]],dtype=torch.float64).mean().item()
            print(key, len(log)//8, "loss %.6f theta %.4f alpha %.4f seconds %.1f" %
                  (avg("losses"), avg("theta"),avg("alpha"),sum(r["seconds"] for r in log)),flush=True)
    assert len(log)==192 and sum(r["cost"]["equilibria"] for r in log)==24576
    assert all(r["cost"]["all_systems"]==128 for r in log)
    torch.save(net.state_dict(),home / "e24.pt")
    save(done,dict(**doc,model=sha(home/"e24.pt"),history=sha(home/"history.json"),
                   head=state(net.head.state_dict()),execution=state(net.fixed["step"].state_dict()),
                   fixed_at_eval=state(net.fixed.state_dict())))
    load(seed)
    return key, sha(done)


if __name__=="__main__":
    torch.set_num_threads(1)
    sig = training_lock()
    TRAIN.mkdir(exist_ok=True)
    assert not (TRAIN/"sealed.json").exists()
    with ProcessPoolExecutor(2) as pool:
        jobs = dict(pool.map(run,(0,1)))
    assert sig == training_lock()
    save(TRAIN/"sealed.json",dict(lock=sig,jobs=jobs))
    print("SEALED",sha(TRAIN/"sealed.json"),flush=True)

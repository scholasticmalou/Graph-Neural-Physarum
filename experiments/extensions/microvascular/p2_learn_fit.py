"""Train only the X3 acceptance head after sealing the E0 checks. Fixed E24."""
from pathlib import Path
from time import perf_counter
import sys

import torch
from p2_learn import (ROOT, ARMS, SEEDS, base, policy, head, state, read, save, sha,
                      batch_source, count, check_ledger, rollout)
from p2_learn_audit import audited


def stamp():
    assert audited() == read(ROOT / "audited.json")
    return dict(inspection=sha(ROOT/"audited.json"), program=sha(Path(__file__)))


def stats(rows, ok, mask):
    t = torch.stack([r["theta"].detach() for r in rows])
    b = torch.stack([r["B"].detach() for r in rows])
    dist = torch.stack([r["dist"].detach() for r in rows])
    occ = torch.zeros_like(ok[0]) if mask is None else mask.any(1)
    return dict(mean=t.mean().item(), lo=t.min().item(), hi=t.max().item(),
                open_sum=t[0, ~occ].sum().item(), open_n=int((~occ).sum()),
                rescue_sum=t[:,occ].sum().item(), rescue_n=int(occ.sum())*15,
                move=b.mean().item(), offset=dist.mean().item(),
                mass=max(v["err"].max().item() for v in rows))


def check_run(stamp0, arm, seed):
    path = ROOT/f"{arm}{seed}"
    rec = read(path/"done.json")
    assert rec["seed"] == seed and rec["arm"] == arm and rec["stamp"] == stamp0
    assert rec["history"] == sha(path/"history.json") and rec["weights"] == sha(path/"e24.pt")
    assert rec["solves"] == 24576 and rec["scale"] == base.SCALE
    net = head(seed)
    assert rec["initial"] == state(net.state_dict())
    net.load_state_dict(torch.load(path/"e24.pt", weights_only=True))
    assert rec["state"] == state(net.state_dict()) != rec["initial"]
    return rec, net.eval().requires_grad_(False)


def fit(arm, seed):
    assert arm in ARMS and seed in SEEDS
    stamp0 = stamp()
    path = ROOT/f"{arm}{seed}"
    path.mkdir(exist_ok=True)
    if (path/"done.json").is_file():
        check_run(stamp0, arm, seed)
        return
    m, net = policy(seed), head(seed).train()
    backbone, initial = state(m.state_dict()), state(net.state_dict())
    e0 = read(ROOT/"audited.json")["cases"][f"{arm}{seed}"]
    assert e0["source"] == [backbone, initial]
    opt = torch.optim.AdamW(net.parameters(), lr=.005, weight_decay=.0001)
    log = []
    checkpoint = path/"progress.pt"
    if checkpoint.exists():
        rec = torch.load(checkpoint, weights_only=True)
        assert (rec["stamp"], rec["initial"]) == (stamp0, initial)
        net.load_state_dict(rec["params"])
        opt.load_state_dict(rec["optimizer"])
        log = rec["history"]
    for meta, g, mask in batch_source(seed):
        i = meta["step"]
        if i < len(log):
            assert all(log[i][k]==v for k,v in meta.items())
            continue
        assert len(log) == i
        tic = perf_counter()
        opt.param_groups[0]["lr"] = meta["lr"]
        opt.zero_grad(set_to_none=True)
        with count() as ledger:
            e, p, ok, rows, _ = rollout(m, net, arm, g, mask)
            loss = (e.mean(0) + base.SCALE * p.mean(0)).mean()
            loss.backward()
        check_ledger(ledger, g.batch_size)
        assert all(v.grad is not None for v in net.parameters())
        assert all(v.grad is None for v in m.parameters())
        first = net.object[0].weight.grad.norm().item()
        last = net.merge[-1].weight.grad.norm().item()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        diag = stats(rows, ok, mask)
        if i == 0:
            assert diag["lo"] == diag["hi"] == .5 and first == 0 and last > 0
        opt.step()
        assert all(torch.isfinite(v).all() for v in net.parameters())
        log.append(dict(**meta, loss=loss.item(), eff=e.mean().item(), gap=p.mean().item(),
                        ok=int(ok[-1].sum()), grad=norm.item(), first_grad=first, out_grad=last,
                        stats=diag, systems=ledger, seconds=perf_counter()-tic))
        if (i+1)%8 == 0:
            assert state(m.state_dict()) == backbone
            tmp = path/"temp.pt"
            torch.save(dict(params=net.state_dict(), optimizer=opt.state_dict(), history=log,
                            stamp=stamp0, initial=initial), tmp)
            tmp.replace(checkpoint)
            save(path/"history.json", log)
            print(arm,seed,(i+1)//8, "sec",round(sum(z["seconds"] for z in log),1),
                  "loss",round(sum(z["loss"] for z in log[-8:])/8,5),
                  "theta",round(sum(z["stats"]["mean"] for z in log[-8:])/8,4),
                  "clip",sum(z["grad"]>1 for z in log), flush=True)
    assert len(log)==192 and sum(z["damaged"] for z in log)==768
    assert any(z["first_grad"]>0 for z in log) and stamp()==stamp0
    assert state(m.state_dict())==backbone
    torch.save(net.state_dict(), path/"e24.pt")
    save(path/"done.json", dict(arm=arm, seed=seed, stamp=stamp0, backbone=backbone,
        initial=initial, state=state(net.state_dict()), scale=base.SCALE,
        seconds=sum(z["seconds"] for z in log), solves=sum(z["systems"]["equilibria"] for z in log),
        weights=sha(path/"e24.pt"), history=sha(path/"history.json")))
    check_run(stamp0, arm, seed)


def sealed():
    seal = stamp()
    entries = {}
    for seed in SEEDS:
        ref = None
        for arm in ARMS:
            key = f"{arm}{seed}"
            rec, _ = check_run(seal, arm, seed)
            assert rec["backbone"] == state(policy(seed).state_dict())
            history = read(ROOT/key/"history.json")
            plan = [{k:r[k] for k in ("ids","step","event","lr","damaged")} for r in history]
            assert len(history) == 192 and sum(v["damaged"] for v in history) == 768
            if ref is not None:
                assert (rec["initial"],rec["backbone"],plan) == ref
            ref = (rec["initial"],rec["backbone"],plan)
            entries[key] = rec
    return dict(stamp=seal, entries=entries)


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "seal":
        record = sealed()
        save(ROOT/"sealed.json",record)
        print("SEALED", sha(ROOT/"sealed.json"),flush=True)
    else:
        fit(sys.argv[1],int(sys.argv[2]))

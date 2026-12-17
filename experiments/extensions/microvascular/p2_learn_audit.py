"""E0: replay each training state once, retain original multiplicity and full temporal VJPs."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
import torch
from p2_learn import (base, ROOT, ARMS, SEEDS, batch_source, policy, head, rollout,
                      check_ledger, count, read, save, sha, state)
from p2_learn_gate import checked


def lock():
    return dict(gates=checked(), audit=sha(Path(__file__)))


def census(seed):
    train, cache = base.data(), base.events()
    seen, slot = Counter(), {}
    for meta, g, mask in batch_source(seed):
        # Both members of a pair have the same, fixed physical starting state.
        if mask is None:
            mask = torch.zeros_like(g.edge_mask)
        assert torch.equal(*mask.chunk(2))
        for j, i in enumerate(meta["ids"]):
            idx = mask[j].nonzero().flatten().tolist()
            assert len(idx) <= 1
            k = (i, idx[0] if idx else -1)
            if k not in slot:
                ok = (cache["occ"][:, i] == mask[j]).all(1)
                slot[k] = int(ok.nonzero()[0, 0])
            seen[k] += 1
    assert len(seen) == 64 + int(cache["count"].sum()) == 252
    assert sum(seen.values()) == 768 and sum(v for k,v in seen.items() if k[1]>=0) == 384
    keys = sorted(seen)
    for j in range(0, len(keys), 14):
        selected = keys[j:j+14]
        ids = torch.tensor([k[0] for k in selected])
        pos = torch.tensor([slot[k] for k in selected])
        occ = cache["occ"][pos,ids]
        graph = base.paired(train.slice(ids), {"Q":cache["flow"][pos,ids]})
        yield graph, torch.cat((occ,occ)), [dict(graph=i, edge=e, side=a, repeats=seen[i,e])
                                        for a in ("D","N") for i,e in selected]


def batch(m, net, arm, g, mask, labels):
    with count() as ledger:
        e, p, ok, rows, _ = rollout(m, net, arm, g, mask)
    check_ledger(ledger, len(labels))
    theta = [r["theta"] for r in rows]
    assert all((v == .5).all() for v in theta)
    assert torch.equal(ok[0], ~mask.any(1))
    falls = ok[:-1] & ~ok[1:]
    first = falls & (falls.cumsum(0) == 1)
    def vjp(val, keep=True):
        grad = torch.stack(torch.autograd.grad(val.sum(), theta, retain_graph=keep))
        assert torch.isfinite(grad).all()
        return grad
    direct = torch.autograd.grad(e[0].sum(), theta[0], retain_graph=True)[0]
    eff = vjp(e.mean(0))
    gap = vjp(base.SCALE * p.mean(0))
    through = vjp(e[-1])
    fall = vjp(base.SCALE * p * first, False)
    assert torch.isfinite(direct).all()
    assert not fall[:,~first.any(0)].any()
    hits = []
    for j, key in enumerate(labels):
        times = ok[:,j].nonzero().flatten()
        exit_step = int(first[:,j].nonzero()[0,0])+1 if first[:,j].any() else None
        hits.append(dict(**key, first=int(times[0]) if len(times) else None, exit=exit_step,
                         final=bool(ok[-1,j]), direct=float(direct[j]),
                         first_gain=rows[0]["gain"][j].item(), eff=eff[:,j].tolist(),
                         gap=gap[:,j].tolist(), complete=(eff+gap)[:,j].tolist(),
                         exit_vjp=fall[:,j].tolist(), terminal=through[:,j].tolist()))
    return hits, ledger


def dist(numbers):
    if not numbers:
        return dict(n=0)
    a = np.asarray(numbers)
    assert np.isfinite(a).all()
    return dict(n=len(a), up=int((a < -1.e-12).sum()), down=int((a > 1.e-12).sum()),
                mean=float(a.mean()), median=float(np.median(a)), mean_abs=float(abs(a).mean()),
                max_abs=float(abs(a).max()))


def report(rows):
    out = {}
    for a in ("D","N"):
        intact = [r for r in rows if r["side"]==a and r["edge"] == -1]
        hit = [r for r in rows if r["side"]==a and r["edge"] >= 0]
        lost = [r for r in hit if r["exit"] is not None]
        prev = [(r,t) for r in lost for t in range(r["first"], r["exit"]-1)]
        data = {k:dist([v[k][0] for v in intact]) for k in ("eff","gap","complete","terminal")}
        data.update(direct=dist([v["direct"] for v in intact]),
                    gain=dist([v["first_gain"] for v in intact]),
                    damaged=len(hit), recovered=sum(v["first"] is not None for v in hit),
                    lost=len(lost), final=sum(v["final"] for v in hit),
                    prev_exit=dist([v["exit_vjp"][t] for v,t in prev]),
                    prev_full=dist([v["complete"][t] for v,t in prev]),
                    earlier=int(sum(any(abs(z)>1.e-12 for z in v["exit_vjp"][:v["exit"]-1])
                                    for v in lost)),
                    earlier_after=int(sum(any(abs(z)>1.e-12 for z in v["exit_vjp"][v["first"]:v["exit"]-1])
                                         for v in lost)))
        for lag in (1,2,3,4):
            ix = [(v,v["exit"]-lag) for v in lost if v["exit"]-lag >= v["first"]]
            data["exit_"+str(lag)] = dist([r["exit_vjp"][t] for r,t in ix])
            data["full_"+str(lag)] = dist([r["complete"][t] for r,t in ix])
        out[a] = data
    return out


def inspect(arm, seed):
    assert arm in ARMS and seed in SEEDS
    stamp = lock()
    path = ROOT/f"e0_{arm}{seed}.json"
    if path.exists():
        assert read(path)["lock"] == stamp
        return
    m, net = policy(seed), head(seed)
    begin = state(m.state_dict()), state(net.state_dict())
    start = perf_counter()
    records = []
    costs = Counter()
    for i, args in enumerate(census(seed)):
        entries, ledger = batch(m, net, arm, *args)
        records.extend(entries)
        costs.update({k:v for k,v in ledger.items() if k != "peak_mass"})
        costs["peak_mass"] = max(costs["peak_mass"], ledger["peak_mass"])
        if (i+1)%3 == 0:
            print(arm,seed,len(records),round(perf_counter()-start,2),flush=True)
    assert len(records)==504 and costs["equilibria"]==504*16
    assert begin == (state(m.state_dict()), state(net.state_dict()))
    assert not any(p.grad is not None for p in list(net.parameters()) + list(m.parameters()))
    unique = report(records)
    exposure = report([r for r in records for _ in range(r["repeats"])])
    assert all(v["terminal"]["mean_abs"]>0 for v in unique.values())
    save(path, dict(lock=stamp, source=list(begin), arm=arm, seed=seed, systems=costs,
         seconds=perf_counter()-start, unique=unique, exposure=exposure, records=records))
    print("E0",arm,seed,"complete",flush=True)


def audited():
    stamp = lock()
    files, cases = {}, {}
    for s in SEEDS:
        starts = []
        for arm in ARMS:
            key = f"{arm}{s}"
            path = ROOT/f"e0_{key}.json"
            rec = read(path)
            assert rec["lock"]==stamp and rec["seed"]==s and rec["arm"]==arm
            files[key] = sha(path)
            cases[key] = {k:rec[k] for k in ("source","unique","exposure","systems","seconds")}
            starts.append(rec["source"])
        assert starts[0]==starts[1]
    return dict(lock=stamp, files=files, cases=cases)


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1]=="seal":
        summary = audited()
        save(ROOT/"audited.json", summary)
        for name, v in summary["cases"].items():
            for side, a in v["unique"].items():
                print(name, side, "T1/15/full up", *(a[k]["up"] for k in ("direct","eff","complete")),
                      "recover/lost/earlier", a["recovered"], a["lost"], a["earlier_after"],
                      "exit down", *(a[k].get("down",0) for k in ("exit_1","exit_2","exit_3")),
                      "previous",a["prev_exit"],a["prev_full"], flush=True)
    else:
        inspect(sys.argv[1], int(sys.argv[2]))

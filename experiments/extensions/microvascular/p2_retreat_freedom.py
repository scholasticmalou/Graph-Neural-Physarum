"""Offline M witness only: same TV, same material bounds, no source/full interval."""
from p2_retreat_support import fill
from p2_retreat_mixed import (M, ROOT, TAGS, X25, core, ops, torch, np, bind,
                              close, read, sha, save, table)


def probe(seed, tag):
    name = f"original{seed}_{tag}"
    file = M/"fields"/(name+".npz")
    assert sha(file) == read(M/"complete.json")["jobs"][name]["raw"]
    with np.load(file) as z:
        d = {k:torch.from_numpy(z[k]) for k in
             "Q G x power h_m f_m source full move alpha margin".split()}
    gd = core.original.prev.get_graphs(tag)[0]["D"][0]
    meta, field = bind(X25, "global_heads", seed, tag, "D")
    with np.load(field) as z:
        g = ops.control(gd, {"Q":torch.from_numpy(z["Q"][0])}, (0, 3))
    co = g.coordinates()
    rows = []
    with ops.count() as ledger:
        for t in range(15):
            x, s, f, tv = [d[k][t] for k in ("x", "source", "full", "move")]
            left, right = core.slope_pair(g, None, co.to_native(x), d["G"][t], x)
            assert (left == right).all()
            score = (d["h_m"][t].square()-d["f_m"][t].square())*left*ops.POWER/d["power"][t, :, None]
            cap_up = (co.upper-x).clamp_min(0.)
            cap_dn = (x-co.lower).clamp_min(0.)
            plus = fill(cap_up, score, tv)
            minus = fill(cap_dn, -score, tv)
            y = x+plus-minus
            assert ((plus*minus).abs() < 1e-15).all()
            close(ops.tv(y, x), tv, 2e-12)
            co.require_feasible(y)
            sol = ops.solved(g, co, None, y)
            upper = score.masked_fill(cap_up <= 1e-12, torch.inf).amin(1)
            lower = score.masked_fill(cap_dn <= 1e-12, -torch.inf).amax(1)
            width = lower-upper
            sl = (score*(y-x)).sum(1)
            assert (sl <= (score*(d["x"][t+1]-x)).sum(1)+1e-10).all()
            cost = sol["dissipation"]*ops.POWER/d["power"][t]-1
            gap = sol["cap_deficit"].amax(1)
            dev = y-x
            rate = d["alpha"][t, :, None]
            breach = (dev-rate*(torch.maximum(s, f)-x)).relu()+(rate*(torch.minimum(s, f)-x)-dev).relu()
            for i, graph in enumerate(meta["history"]):
                rows.append(dict(tag=tag, seed=seed, graph=graph, step=t+1, i=i,
                                 margin=d["margin"][t, i].item(), derivative_gap=width[i].item(),
                                 tv=tv[i].item(), moved=ops.tv(y, x)[i].item(),
                                 outside=breach[i].sum().item(), slope=sl[i].item(), cost=cost[i].item(),
                                 deficit=gap[i].item(), safe=int(gap[i] <= 1e-6)))
    assert ledger["all_systems"] == ledger["equilibria"] == len(rows)
    assert ledger["peak_mass"] < 1e-8
    return rows, dict(ledger)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    sig = sha(M/"support.json")
    assert sig == "0bba10fd533a37176b03237ad943abad3a9813bd79ac9aedf72fc37951b31b49"
    result, book = [], {}
    for tag in TAGS:
        for seed in (0, 1):
            batch, entry = probe(seed, tag)
            result.extend(batch)
            book[f"{tag}_{seed}"] = entry
    assert len(result) == 1200
    proof = dict(parent=sig, code=sha(ROOT/"p2_retreat_freedom.py"),
                 table=table("M_FREEDOM", result), book=book)
    save(M/"freedom.json", proof)
    print("PASS", len(result), sha(M/"freedom.json"))


if __name__ == "__main__":
    main()

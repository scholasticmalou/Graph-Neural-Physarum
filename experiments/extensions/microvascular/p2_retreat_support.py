"""Post hoc mixed-boundary diagnostic. Lower support at fixed and free source/full quota."""
from p2_retreat_mixed import (M, STEM, ROOT, TAGS, X25, core, ops, torch, np, bind,
                              close, read, sha, save, table)


def fill(cap, score, volume):
    order = score.argsort(dim=1, stable=True)
    capacity = cap.gather(1, order)
    budget = volume[:, None]-(capacity.cumsum(1)-capacity)
    chosen = torch.minimum(capacity, budget.clamp_min(0.))
    placed = torch.zeros_like(cap).scatter_(1, order, chosen)
    close(placed.sum(1), volume, 2e-12)
    # Exchange verification: no cheaper unused capacity than the most expensive selected item.
    unused = score.masked_fill(cap-placed < 1e-12, torch.inf).amin(1)
    used = score.masked_fill(placed < 1e-12, -torch.inf).amax(1)
    assert ((used <= unused+1e-12) | (volume < 1e-12)).all()
    return placed


def locations(s, f, t, score):
    d = f-s
    v = ops.tv(s, f)
    lo = torch.minimum(s, f)
    yield "s", s
    yield "f", f
    yield "flat", s+t[:, None]*d
    yield "quota", s+fill(d.relu(), score, v*t)-fill((-d).relu(), -score, v*t)
    yield "interval", lo+fill(d.abs(), score, v)


def analyze(label, tag, seed, mark):
    block = f"{label}{seed}_{tag}"
    name = M/"fields"/(block+".npz")
    assert sha(name) == mark["jobs"][block]["raw"]
    with np.load(name) as z:
        d = {k:torch.from_numpy(z[k]) for k in
             "Q P G x power h_m f_m dot_m source full alpha theta proposal beta ok".split()}
    gd = core.original.prev.get_graphs(tag)[0]["D"][0]
    meta, field = bind(X25, "global_heads", seed, tag, "D")
    with np.load(field) as z:
        g = ops.control(gd, {"Q":torch.from_numpy(z["Q"][0])}, (0, 3))
    co = g.coordinates()
    step_rows = []
    with ops.count() as ledger:
        for t in range(15):
            x = d["x"][t]
            s, f, th, a = [d[k][t] for k in ("source", "full", "theta", "alpha")]
            neg, pos = core.slope_pair(g, None, co.to_native(x), d["G"][t], x)
            assert (neg == pos).all()
            scale = d["power"][t]
            coef = (d["h_m"][t].square()-d["f_m"][t].square())*pos*ops.POWER/scale[:, None]
            def slope(z):
                return (coef*(z-x)).sum(1)*a
            values = dict(beta=d["beta"][t], alpha=a, theta=th, origin=slope(d["proposal"][t]),
                          served=d["ok"][t], after=d["ok"][t+1], actual=d["power"][t+1]/scale-1)
            close(values["origin"], d["dot_m"][t]/scale, 1e-9)
            for typ, candidate in locations(s, f, th, coef):
                assert (candidate>=torch.minimum(s, f)-1e-12).all() and (candidate<=torch.maximum(s, f)+1e-12).all()
                if typ in ("quota", "flat"):
                    ops.check_mass(candidate, s, f, th)
                co.require_feasible(candidate)
                y = x+a[:, None]*(candidate-x)
                sol = ops.solved(g, co, None, y)
                values[typ] = slope(candidate)
                values[typ+"_actual"] = sol["dissipation"]*ops.POWER/scale-1
                values[typ+"_served"] = sol["cap_deficit"].amax(1)<=1e-6
                values[typ+"_tv"] = ops.tv(y, x)
            for k in ("s", "f", "flat", "quota", "origin"):
                assert (values["interval"] <= values[k]+1e-9).all()
            assert (values["quota"] <= torch.minimum(values["flat"], values["origin"])+1e-9).all()
            for i, graph in enumerate(meta["history"]):
                step_rows.append(dict(arm=label, tag=tag, seed=seed, graph=graph, step=t+1, i=i,
                                      **{k:v[i].item() for k, v in values.items()}))
    assert ledger["all_systems"] == ledger["equilibria"] == 5*len(step_rows)
    assert ledger["peak_mass"] < 1e-8
    return step_rows, dict(ledger)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    sig = sha(M/"complete.json")
    assert sig == "b15eb67d0f20215645a618bd837816a67ab9c4b31e635059af435c166ad9da73"
    result, book = [], {}
    for tag in TAGS:
        for seed in (0, 1):
            batch, entry = analyze("original", tag, seed, read(M/"complete.json"))
            result.extend(batch)
            book[f"{tag}_{seed}"] = entry
    assert len(result) == 1200
    proof = dict(parent=sig, code=sha(ROOT/"p2_retreat_support.py"),
                 table=table("M_SUPPORT", result), book=book)
    save(M/"support.json", proof)
    print("PASS", len(result), sha(M/"support.json"))


if __name__ == "__main__":
    main()

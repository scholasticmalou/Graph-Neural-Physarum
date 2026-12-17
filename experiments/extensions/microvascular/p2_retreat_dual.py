"""Column reuse and an independent support-function certificate on every read-only M trajectory."""
from p2_retreat_mixed import (M, ROOT, TAGS, ARMS, core, ops, torch, np, close, read, sha, save, table)


def support(cost, length, amount):
    # Lagrange dual of box-constrained allocation, evaluated at its weighted quantile.
    values, order = cost.sort(dim=1)
    below = length.gather(1, order).cumsum(1) < amount[:, None]
    i = below.long().sum(1).clamp_max(values.shape[-1]-1)
    price = values.gather(1, i[:, None])[:, 0]
    return price*amount + (length*(cost-price[:, None]).clamp_max(0.)).sum(1)


def per_block(meta, g, arm, seed, tag, log):
    path = M/"fields"/(f"{arm}{seed}_{tag}.npz")
    assert sha(path) == log["raw"]
    fields = "source full theta alpha x power h_m f_m Q G q_s q_f dot_m".split()
    with np.load(path) as z:
        b = {k:torch.from_numpy(z[k]) for k in fields}
    co = g.coordinates()
    out = []
    for t in range(15):
        x, s, f, h, v, alpha, theta, q, power, G = [
            b[k][t] for k in ("x", "source", "full", "h_m", "f_m", "alpha", "theta", "Q", "power", "G")]
        dp = h+v
        close(q, dp*G, 1e-9)
        left, slope = core.slope_pair(g, None, co.to_native(x), G, x)
        assert torch.equal(left, slope)
        scale = ops.POWER/power
        coeff = (h.square()-v.square())*slope*scale[:, None]
        memo = {}
        for label, y in [("s", s), ("f", f)]:
            pulse = slope*(y-x)*dp
            dq = b["q_"+label][t]-q
            same_column = (dp*(2*dq-pulse)).sum(1)*scale
            split = ((y-x)*coeff).sum(1)
            close(split, same_column, 1e-9)
            memo[label] = same_column
            memo[label+"_err"] = (same_column-split).abs()
        size = ops.tv(s, f)
        fixed = memo["s"]+support(coeff, (f-s).relu(), theta*size)+support(-coeff, (s-f).relu(), theta*size)
        free = ((torch.minimum(s, f)-x)*coeff).sum(1)+support(coeff,(s-f).abs(),size)
        achieved = b["dot_m"][t]/power
        assert (free <= fixed+1e-9).all() and (fixed*alpha <= achieved+1e-9).all()
        memo.update(rate=alpha, quota=alpha*fixed, interval=alpha*free, executed=achieved,
                    uniform=alpha*((1-theta)*memo["s"]+theta*memo["f"]))
        for j, key in enumerate(meta["keys"]):
            out.append(dict(arm=arm, seed=seed, tag=tag, i=j, graph=key, step=t+1,
                            **{k:u[j].item() for k,u in memo.items()}))
    return out


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    sig = sha(M/"complete.json")
    assert sig == "b15eb67d0f20215645a618bd837816a67ab9c4b31e635059af435c166ad9da73"
    doc = read(M/"complete.json")
    detail = []
    with ops.count() as calls:
        for tag in TAGS:
            panels, meta = core.original.prev.get_graphs(tag)
            # Only material geometry is used; D and M share it exactly.
            geom = panels["D"][0]
            for label in ARMS:
                for seed in (0, 1):
                    entry = doc["jobs"][f"{label}{seed}_{tag}"]
                    detail.extend(per_block(meta, geom, label, seed, tag, entry))
    assert not calls["all_systems"] and not calls["equilibria"] and len(detail)==6000
    sums = []
    for a in ARMS:
        for section in ("all", "T1", "later"):
            group = [r for r in detail if r["arm"]==a and
                     (section=="all" or (section=="T1")== (r["step"]==1))]
            sums.append(dict(arm=a, group=section, n=len(group),
                   either=sum(min(r["s"],r["f"])<0 for r in group),
                   both=sum(max(r["s"],r["f"])<0 for r in group),
                   s=sum(r["s"]<0 for r in group), f=sum(r["f"]<0 for r in group),
                   mixed=sum(r["uniform"]<0 for r in group),
                   free=sum(r["interval"]<0 for r in group),
                   fixed=sum(r["quota"]<0 for r in group),
                   executed=sum(r["executed"]<0 for r in group),
                   excluded=sum(r["interval"]>=0 for r in group),
                   max_column_error=max(max(r["s_err"],r["f_err"]) for r in group)))
    proof = dict(parent=sig, calls=dict(calls), code=sha(ROOT/"p2_retreat_dual.py"),
                 summary=table("M_RANGE",sums), rows=table("M_DETAIL",detail))
    save(M/"dual.json", proof)
    for r in sums:
        if r["group"]=="all":
            print(r)
    print("PASS", sha(M/"dual.json"))


if __name__ == "__main__":
    main()

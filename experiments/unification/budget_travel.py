"""U11 post hoc movement-matched comparison. One extra equilibrium per pair."""
from concurrent.futures import ProcessPoolExecutor
import csv
from budget_physics import *
from budget_gate import seal

SPEC2 = "GENFP_U11_TRAVEL_2026-12-16.md"


def shared(name, kind, block, seed, dim, pin):
    if kind == "paired":
        q = U10/"paired/shared"/f"early{seed}_{name[7:]}.npz"
    elif kind == "micro":
        q = U10/"micro"/f"local{seed}_{name[6:]}.npz"
    else:
        q = U10/f"transfer/{name}.npz"
    assert digest(q) == pin
    with np.load(q) as a:
        if kind == "paired":
            i = int(block)
            return a["x"][i,:,:,:dim], -a["gain"][i], a["violation"][i]<=1.e-6
        z = block+"/shared/" if kind == "micro" else f"shared{seed}/"
        return a[z+"x"], a[z+("p" if kind=="micro" else "j")], a[z+"m"] >= 0


def match(ds, a, b):
    curves = [a[0],b[0]]
    distance = [np.abs(np.diff(x, axis=0)).sum(-1).cumsum(0)*.5 for x in curves]
    cap = np.minimum(*[v[-1] for v in distance])
    deep = distance[0][-1] > distance[1][-1]
    col = np.arange(len(cap))
    y = np.empty_like(curves[0][0])
    out = dict(cap=cap)
    for prefix, curve, travel, cut in zip(("a","b"),curves,distance,(deep,~deep)):
        t = np.minimum((travel < cap).sum(0),14)
        prev = np.vstack([np.zeros_like(cap),travel])[t,col]
        step = travel[t,col] - prev
        alpha = (cap-prev)/np.maximum(step,1.e-20)
        assert np.all((alpha >= -1.e-10) & (alpha <= 1.+1.e-10))
        z = curve[t,col]
        point = z+alpha[:,None]*(curve[t+1,col]-z)
        np.testing.assert_allclose(prev+.5*abs(point-z).sum(1),cap,atol=1.e-11,rtol=1.e-10)
        y[cut] = point[cut]
        out[prefix+"_at"] = np.where(cut,t+alpha,15.)
        out[prefix+"_length"] = travel[-1]
    ds.count.clear()
    check,_ = probe(ds,torch.from_numpy(y),False)
    assert ds.count["loaded"] == len(cap)
    for prefix, (_,j,ok), cut in zip(("a","b"),(a,b),(deep,~deep)):
        now = np.where(cut,check["j"].numpy(),j[-1])
        valid = np.where(cut,check["ok"].numpy(),ok[-1])
        use = np.arange(16)[:,None] <= out[prefix+"_at"]
        prices = np.where(ok & use,j,np.inf)
        best = np.minimum(prices.min(0), np.where(valid, now, np.inf))
        out[prefix+"_j"] = now
        out[prefix+"_ok"] = valid
        out[prefix+"_best"] = np.where(np.isfinite(best),best,np.nan)
    return out


def job(args):
    case, pin = args
    name, kind, _ = case
    assert digest(OUT/(name+".json")) == pin
    info = read(OUT/(name+".json"))
    assert digest(OUT/(name+".npz")) == info["data"]
    rows = []
    with np.load(OUT/(name+".npz")) as a:
        for block, ds in batches(case):
            b = tuple(a[block+"/MD/"+k][:16] for k in ("x","j","ok"))
            for seed in (0,1):
                key = info["blocks"][block][f"equal{seed}"]["reference"]
                other = shared(name,kind,block,seed,ds.x.shape[1],key)
                np.testing.assert_allclose(other[0][0],b[0][0],atol=1e-11)
                scores = match(ds,other,b)
                for i in range(len(ds.x)):
                    rows.append(dict(case=f"{name}/{block}/{i}",seed=seed,
                                     **{k:v[i] for k,v in scores.items()}))
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert read(HERE/"gate.json")["seal"] == seal()
    raw = digest(OUT/"complete.json")
    assert raw == "afa1269ae7ba9c93fb725f73715ea4f1457b0ffb56da47608bef40cd78507b2e"
    data = read(OUT/"complete.json")["files"]
    with ProcessPoolExecutor(8) as pool:
        rows = sum(pool.map(job,[(a, data[a[0]]) for a in tasks()]),[])
    assert len({(v["case"],v["seed"]) for v in rows}) == len(rows) == 3342
    fn = HERE/"distance.csv"
    with fn.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    save(HERE/"distance.json",dict(raw=raw, data=digest(fn), script=digest(Path(__file__)),
                                    protocol=digest(HERE/SPEC2), equilibria=len(rows)))
    print("PASS",len(rows),digest(HERE/"distance.json"))

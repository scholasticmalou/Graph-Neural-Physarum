"""Generate analytic trajectories and first-exchange counterfactuals on the U10 inputs."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from budget_physics import *
from budget_gate import seal


def inputs(name, family, block, seed, width):
    if family == "micro":
        folder, key = family, f"local{seed}_"+name[6:]
    elif family == "paired":
        folder, key = family, f"shared/early{seed}_"+name[7:]
    else:
        folder, key = "transfer", name
    path = U10/folder/key
    h = read(U10/folder/"complete.json")["files"][key]
    assert digest(path.with_suffix(".json")) == h
    meta = read(path.with_suffix(".json"))
    pin = meta.get("data",meta.get("raw"))
    assert digest(path.with_suffix(".npz")) == pin
    with np.load(path.with_suffix(".npz")) as a:
        if family == "paired":
            j = -a["gain"][int(block),0]
            ok = a["violation"][int(block),0] <= 1.e-6
            x = a["x"][int(block)]
            assert not x[...,width:].any()
            x = x[...,:width]
        else:
            prefix = block+"/shared/" if family == "micro" else f"shared{seed}/"
            j = a[prefix+("p" if family == "micro" else "j")][0]
            ok = a[prefix+"m"][0] >= 0
            x = a[prefix+"x"]
    return x[:2], j, ok, pin


def check(x0, j0, ok0, ref):
    np.testing.assert_allclose(x0, ref["x"][0], atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(j0, ref["j"][0], rtol=1.e-8, atol=1.e-10)
    np.testing.assert_array_equal(ok0, ref["ok"][0])


def process(args):
    job, code = args
    name, family, params = job
    path = OUT / name
    meta = path.with_suffix(".json")
    packet = path.with_suffix(".npz")
    if meta.exists():
        doc = read(meta)
        assert doc["code"] == code and doc["data"] == digest(packet)
        return name, digest(meta)
    ledger, archive = {}, {}
    for block, ds in batches(job):
        b = len(ds.x)
        steps = 30 if family == "heat" or (family == "water" and params[1] == 85) else 15
        desc = dict(n=ds.n, keys=ds.keys, steps=steps, label=getattr(ds,"label",""))
        ledger[block] = desc

        def keep(arm, values, bill):
            desc[arm] = bill
            for k, a in values.items():
                assert np.isfinite(a).all(), (name, block, k)
                archive[f"{block}/{arm}/{k}"] = a

        start = perf_counter()
        md = run_md(ds, steps, False)
        keep("MD", md, dict(**ds.count, seconds=perf_counter()-start))
        start = perf_counter()
        bt = run_md(ds, steps, True)
        keep("BT", bt, dict(**ds.count, seconds=perf_counter()-start))
        np.testing.assert_array_equal(md["x"][:2], bt["x"][:2])
        if family == "micro":
            start = perf_counter()
            unit = ds.unit()
            check(unit["x"][0], unit["j"][0], unit["ok"][0], md)
            keep("Unit", unit, dict(loaded=16*b, grad=16*b, seconds=perf_counter()-start))
        for seed in (0,1):
            x, j, ok, pin = inputs(name, family, block, seed, ds.x.shape[1])
            check(x[0], j, ok, md)
            start = perf_counter()
            tv_check = equal(ds, x[1], md["x"][1])
            keep(f"equal{seed}", tv_check, dict(**ds.count, seconds=perf_counter()-start, reference=pin))
    np.savez_compressed(packet, **archive)
    save(meta, dict(code=code, data=digest(packet), family=family, blocks=ledger))
    if family != "heat" or int(name[4:])%32 == 0:
        print(name, len(ledger), flush=True)
    return name, digest(meta)


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert read(HERE/"gate.json")["seal"] == seal()
    code = dict(gate=digest(HERE/"gate.json"), script=digest(Path(__file__)))
    jobs = list(tasks())
    assert len(set(j[0] for j in jobs)) == len(jobs) == 216
    OUT.mkdir(exist_ok=True)
    start = perf_counter()
    with ProcessPoolExecutor(8) as pool:
        files = dict(pool.map(process, [(j, code) for j in jobs]))
    assert len(files) == 216 and read(HERE/"gate.json")["seal"] == seal()
    assert code["script"] == digest(Path(__file__))
    save(OUT/"complete.json",dict(files=files,code=code,seconds=perf_counter()-start))
    print("PASS", digest(OUT/"complete.json"))

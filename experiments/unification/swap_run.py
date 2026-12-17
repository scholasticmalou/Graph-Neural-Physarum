"""Run the U12 jobs on the original U11 physical distribution. Resume sealed shards only."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter
from swap_core import *

OUT = HERE/"raw"


@torch.no_grad()
def process(job,seed,pin):
    name,kind,_ = job
    key = name+f"_{seed}"
    dest = OUT/(key+".npz")
    meta = dest.with_suffix(".json")
    if meta.exists():
        info = read(meta)
        assert info["code"]==pin and info["data"]==digest(dest)
        return key,digest(meta)
    net = load("shared",seed)
    desc = {}
    records = {}
    for b,ds in batches(job):
        nn,gg = frozen(name,kind,b,ds,seed)
        summary = dict(size=len(ds.x))
        desc[b] = summary
        tic = perf_counter()
        fixed,bill = local(ds,nn)
        summary["local"] = dict(bill,seconds=perf_counter()-tic)
        records.update({f"{b}/local/{k}":v for k,v in fixed.items()})
        for arm in ("GN","NG"):
            tic = perf_counter()
            path,bill = rollout(ds,net,arm,None)
            summary[arm] = dict(bill,seconds=perf_counter()-tic)
            np.testing.assert_array_equal(path["ok"][1],fixed[arm+"_ok"][0])
            np.testing.assert_allclose(path["j"][1],fixed[arm][0],atol=1.e-8,rtol=1.e-7)
            np.testing.assert_allclose(path["request"][0],fixed[arm[-1].lower()][0],atol=1.e-9,rtol=1.e-8)
            for k,v in path.items():
                assert np.isfinite(v).all(), (name,b,k)
                records[f"{b}/{arm}/{k}"] = v
    np.savez_compressed(dest,**records)
    save(meta,dict(code=pin,name=name,kind=kind,seed=seed,data=digest(dest),blocks=desc))
    return key,digest(meta)


if __name__=="__main__":
    torch.set_num_threads(1)
    assert read(HERE/"gate.json")["inputs"]==locked()
    pin = dict(gate=digest(HERE/"gate.json"),script=digest(Path(__file__)))
    OUT.mkdir(exist_ok=True)
    start = perf_counter()
    files = {}
    with ProcessPoolExecutor(10) as pool:
        work = {pool.submit(process,j,s,pin):(j[0],s) for j in tasks() for s in (0,1)}
        assert len(work)==432
        for future in as_completed(work):
            try:
                key,h = future.result()
            except Exception:
                print("failed",work[future],flush=True)
                raise
            files[key]=h
            if len(files)%32==0 or not key.startswith("heat"):
                print(len(files),key,round(perf_counter()-start,1),flush=True)
    assert len(files)==432 and pin["script"]==digest(Path(__file__))
    assert read(HERE/"gate.json")["inputs"]==locked()
    save(OUT/"complete.json",dict(files=files,code=pin,seconds=perf_counter()-start))
    print("PASS",digest(OUT/"complete.json"))

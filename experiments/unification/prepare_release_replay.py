"""Archive-side fixture extraction. The clean process reads data only, not historical modules."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ["GENFP_U11"])
from budget_physics import batches, tasks, torch, read, save, digest, U10, OUT
from budget_gate import seal
from budget_travel import shared

DATA = HERE/"inputs"


def primitive(obj):
    return {f.name:getattr(obj, f.name) for f in fields(obj) if f.init}


def fixture(kind, ds, params):
    if kind=="micro":
        return dict(batch=primitive(ds.g), occlusion=ds.mask)
    if kind=="heat":
        net = primitive(params[0])
        for key in ("lengths","heat","fixed","area","limit"):
            net[key] = tuple(map(float,net[key]))
        return dict(network=net)
    if kind=="water":
        return dict(batch=primitive(ds.g), chart=primitive(ds.co))
    paired = kind=="paired"
    return dict(chart=primitive(ds.co), topology=primitive(ds.top),
                fixed_values=ds.base, loads=ds.j if paired else ds.loads,
                service=primitive(ds.obj) if paired else None, nodal=ds.nodal if paired else None,
                weight=ds.w if paired else None)


def process(job):
    name,kind,arg = job
    meta = OUT/(name+".json")
    assert read(OUT/"complete.json")["files"][name]==digest(meta)
    info = read(meta)
    payload = {}
    for b,ds in batches(job):
        block = info["blocks"][b]
        assert block["keys"]==ds.keys
        ref = {}
        for seed in (0,1):
            h = block[f"equal{seed}"]["reference"]
            x,j,ok = shared(name,kind,b,seed,ds.x.shape[1],h)
            ref[seed] = dict(x=torch.from_numpy(x.copy()),j=torch.from_numpy(j.copy()),
                             ok=torch.from_numpy(ok.copy()),source=h)
        payload[b] = dict(inputs=fixture(kind,ds,arg), initial=ds.x, truth=ref)
    path = DATA/(name+".pt")
    torch.save(dict(name=name,kind=kind,blocks=payload),path)
    return name,digest(path)


if __name__=="__main__":
    torch.set_num_threads(1)
    lock = seal()
    assert digest(OUT/"complete.json")=="afa1269ae7ba9c93fb725f73715ea4f1457b0ffb56da47608bef40cd78507b2e"
    DATA.mkdir(exist_ok=True)
    jobs = list(tasks())
    with ProcessPoolExecutor(6) as pool:
        files = dict(pool.map(process, jobs))
    assert len(files)==216 and lock==seal()
    save(DATA/"index.json",dict(files=files,parents=lock["input"],source=digest(Path(__file__))))
    print("PASS",len(files),digest(DATA/"index.json"))

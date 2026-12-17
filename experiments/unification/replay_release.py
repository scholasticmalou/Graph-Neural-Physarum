"""Clean FP64 regression: no access to the historical policy builders or training modules."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.genfp import GenFP, Goal, Task, design
from src.genfp_response import Objects
from src.material_coordinates import MaterialCoordinates
from src.physical_observables import PreparedTopology
from src.determinism import sha256_file
from experiments.transport_adapters import Linear, Microvascular, Thermal, Water
from experiments.extensions.microvascular.microvascular_physics import MicrovascularBatch
from experiments.extensions.thermal.thermal_physics import ThermalNetwork
from src.hanoi_hydraulics import WaterNetworkBatch

GATE = ("paired_24_1","paired_48_0","elec002","water012","water013","micro_id_24_small",
        "micro_M_42","heat016","heat024")
INPUTS = "057930e93d2d6548fcfcae1b5a3a2f8595d38925cdf102f7b2b9c5f7e741484d"


def case(kind, block, fixture):
    v, x = fixture["inputs"], fixture["initial"]
    if kind == "micro":
        adapter = Microvascular(MicrovascularBatch(**v["batch"]),x,occlusion=v["occlusion"])
        return adapter, Task(recovery=block.endswith("_event"))
    if kind == "heat":
        return Thermal(ThermalNetwork(**v["network"]),x), Task(Goal.TEMPERATURE)
    chart = MaterialCoordinates(**v["chart"])
    if kind == "water":
        return Water(WaterNetworkBatch(**v["batch"]),chart,x,head_scale=70.), Task()
    assert kind in ("paired","elec")
    service = None if v["service"] is None else Objects(**v["service"])
    adapter = Linear(chart,x,PreparedTopology(**v["topology"]),v["fixed_values"],v["loads"],
                     service=service,nodal=v["nodal"])
    return adapter, Task() if kind=="elec" else Task(Goal.MIXED,v["weight"])


@lru_cache(None)
def load(directory,seed,device):
    path = directory/f"genfp_shared_seed{seed}.pt"
    record = json.loads((directory/"manifest.json").read_bytes())["models"][path.name]
    assert sha256_file(path)==record["sha256"]
    model = GenFP.from_checkpoint(path,device=device,expected_seed=seed)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    return model


def compare(obs, truth, nsteps):
    x,j,ok = [truth[k][:nsteps+1].cpu() for k in ("x","j","ok")]
    px,pj = obs.shares.cpu(),obs.cost.cpu()
    torch.testing.assert_close(px,x,atol=1.e-9,rtol=1.e-8)
    torch.testing.assert_close(pj,j,atol=1.e-9,rtol=1.e-8)
    assert torch.equal(obs.feasible.cpu(),ok)
    expected = j.masked_fill(~ok,torch.inf).argmin(0).masked_fill(~ok.any(0),-1)
    assert torch.equal(obs.best_at.cpu(),expected)
    available = expected>=0
    assert obs.best_shares.cpu()[~available].isnan().all()
    torch.testing.assert_close(obs.best_shares.cpu()[available],x[expected[available],available],
                               atol=1.e-9,rtol=1.e-8)
    # Compare the entire saved material vector per graph per step, not just totals.
    return dict(frames=j.numel(),x_exact=int((px==x).all(2).sum()),cost_exact=int((pj==j).sum()),
                x_max=float((x-px).abs().max()),cost_max=float((j-pj).abs().max()),
                best_at=obs.best_at.tolist(),last_ok=obs.feasible[-1].tolist(),
                last=obs.success[-1].tolist(),best=obs.best_success.tolist(),held=obs.held.tolist(),
                calls=obs.calls)


def replay(root, name, checksum, seed, device, pin, out):
    key = f"{name}_{seed}"
    dest = out/(key+".json")
    if dest.exists():
        assert json.loads(dest.read_bytes())["pin"]==pin
        return key,sha256_file(dest)
    f = root/"inputs"/(name+".pt")
    assert sha256_file(f)==checksum
    cpu = torch.load(f,weights_only=True,map_location="cpu")
    data = cpu if device=="cpu" else torch.load(f,weights_only=True,map_location=device)
    model = load(root/"models",seed,device)
    steps = 15 if device=="cpu" else 1
    records = {}
    for block,fixture in data["blocks"].items():
        adapter, task = case(data["kind"],block,fixture)
        path = design(model,adapter,task,steps=steps)
        b = len(adapter.initial)
        assert path.calls["loaded"]==(steps+1)*b
        assert (path.calls["forward"],path.calls["transpose"])==(4*steps*b,2*steps*b)
        records[block] = compare(path,cpu["blocks"][block]["truth"][seed],steps)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(pin=pin,kind=data["kind"],name=name,seed=seed,blocks=records),
                              allow_nan=False))
    tmp.replace(dest)
    return key,sha256_file(dest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path,help="directory containing signed inputs/ and models/")
    parser.add_argument("--stage",choices=["cpu","cuda","full"],required=True)
    args = parser.parse_args()
    if not __debug__ or any(k.startswith("GENFP_") for k in os.environ):
        raise RuntimeError("Use a clean interpreter: no archived GENFP_* paths or disabled checks")
    root, stage = args.root,args.stage
    torch.set_num_threads(1)
    idx = root/"inputs/index.json"
    assert sha256_file(idx)==INPUTS
    files = json.loads(idx.read_bytes())["files"]
    assert len(files)==216
    scripts = {str(f.relative_to(ROOT)):sha256_file(f) for where in ("src","experiments")
               for f in sorted((ROOT/where).rglob("*.py"))}
    pin = dict(inputs=INPUTS,models=sha256_file(root/"models/manifest.json"),scripts=scripts)
    device = "cuda" if stage=="cuda" else "cpu"
    out = root/"replay"/stage
    out.mkdir(parents=True,exist_ok=True)
    if stage=="full":
        for check in ("cpu","cuda"):
            report = json.loads((root/"replay"/check/"complete.json").read_bytes())
            assert len(report["files"])==len(GATE)*2 and report["pin"]==pin
    names = GATE if stage!="full" else sorted(files,key=lambda k:not k.startswith("micro"))
    begin = time.monotonic()
    result = {}
    jobs = [(root,name,files[name],s,device,pin,out) for name in names for s in (0,1)]
    if stage=="full":
        with ProcessPoolExecutor(10) as pool:
            tasks = {pool.submit(replay,*args):args[1] for args in jobs}
            for future in as_completed(tasks):
                key,h = future.result()
                result[key]=h
                if len(result)%36==0:
                    print(len(result),key,round(time.monotonic()-begin,2),flush=True)
    else:
        for args in jobs:
            key,h = replay(*args)
            result[key]=h
            print(key,flush=True)
    assert len(result)==len(jobs)
    done = out/"complete.json"
    done.write_text(json.dumps(dict(files=result,seconds=time.monotonic()-begin,pin=pin,
                                   version=str(torch.__version__),stage=stage)))
    print("PASS",stage,len(result),sha256_file(done))


if __name__=="__main__":
    main()

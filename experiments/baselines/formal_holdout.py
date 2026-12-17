"""Seal water endpoints independently of training, before looking at any model outputs."""
import json
from pathlib import Path
import sys
import torch
import freeze_pressure_alignment as source
from freeze_competition import topology_keys, WaterNetworkBatch, load_panels, sha256_file

OLD=Path("/mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD")
ROOT=Path("test")
SPECS={name:(n,lo,hi,seed+1510000) for name,(n,lo,hi,seed) in source.f.SPECS.items()}


def seal():
    seen=set()
    for k in ("independent","confirm","final","next","holdout"):
        for cfg in json.loads((OLD/k/"seal.json").read_text()).values():
            seen.update(cfg["keys"])
    assert len(seen)==400
    for path in [Path("panels.pt"),Path("prev/fresh.pt")]:
        for data in load_panels(path,"cpu")[0].values():
            seen.update(topology_keys(data[0]))
    for cfg in json.loads(Path("frozen.json").read_text()).values():
        seen.update(cfg["keys"])
    old=len(seen)
    manifest={}
    for name,spec in SPECS.items():
        path=ROOT/f"{name}.pt"
        raw=torch.load(path,weights_only=True)
        keys=[list(topology_keys(WaterNetworkBatch(**r["graph"]))) for r in raw["blocks"]]
        assert len(keys[0])==len(set(keys[0]))==spec[0] and keys[0]==keys[1] and not seen.intersection(keys[0])
        seen.update(keys[0])
        manifest[name]=dict(spec=spec,keys=keys[0],sha=sha256_file(path),pools=raw['pools'])
    assert len(seen)-old==80
    lock=ROOT/"seal.json"
    lock.write_text(json.dumps(manifest,indent=2))
    print("topologies",old,80,sha256_file(lock))


if __name__=="__main__":
    torch.set_num_threads(1)
    source.f.enable_strict_determinism(0)
    ROOT.mkdir(exist_ok=True)
    assert not (ROOT/"seal.json").exists()
    source.DEST,source.SPECS=ROOT,SPECS
    key=sys.argv[1]
    if key=="seal":
        seal()
    else:
        source.freeze(key)

"""Independently seeded pressure challenge and unfiltered nominal transfer panels."""
import sys
from pathlib import Path
import json

import torch
from freeze_demand_release import (build,paired_panel,topology_keys,load_graphs,load_panels,
                                    WaterNetworkBatch,sha256_file,enable_strict_determinism)


DEST=Path("independent")
SPECS={"id":(24,18,26,954011),"ood":(16,38,46,954121),
       "normal_id":(24,18,26,954241),"normal_ood":(16,38,46,954341)}


def read(name):
    return torch.load(DEST/f"{name}.pt",weights_only=True)


def seal():
    used=set()
    for path in ("panels.pt","fresh.pt"):
        for pair in load_panels(Path(path),"cpu")[0].values():
            used.update(topology_keys(pair[0]))
    for original in load_graphs().values():
        used.update(topology_keys(original))
    for old in json.loads(Path("frozen.json").read_text()).values():
        used.update(old["keys"])
    sealed={}
    for name,spec in SPECS.items():
        pack=read(name)
        graphs=[WaterNetworkBatch(**b["graph"]) for b in pack["blocks"]]
        keys=[list(topology_keys(g)) for g in graphs]
        assert keys[0]==keys[1] and not used.intersection(keys[0])
        assert len(set(keys[0]))==spec[0]
        used.update(keys[0])
        sealed[name]=dict(spec=spec,keys=keys[0],sha=sha256_file(DEST/f"{name}.pt"),pools=pack["pools"])
    (DEST/"seal.json").write_text(json.dumps(sealed))
    print("seal",sha256_file(DEST/"seal.json"))


if __name__=="__main__":
    torch.set_num_threads(1)
    enable_strict_determinism(0)
    key=sys.argv[1]
    if key=="seal":
        seal()
    elif key.startswith("normal"):
        graphs=paired_panel(SPECS[key])
        torch.save(dict(blocks=[dict(graph=vars(g)) for g in graphs],pools=1),DEST/f"{key}.pt")
    else:
        build(str(DEST/key),spec=SPECS[key],max_pools=64)

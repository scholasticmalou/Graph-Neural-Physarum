"""One new holdout; same generator, no overlap with competition or older panels."""
from pathlib import Path
import json
import sys

import torch
import freeze_competition as f


DEST=Path("confirm")
SPECS={name:(size,lo,hi,seed+10000) for name,(size,lo,hi,seed) in f.SPECS.items()}


def freeze(key):
    if key=="seal":
        f.DEST=DEST
        f.SPECS=SPECS
        f.seal()
        keys=lambda p:{k for v in json.loads(p.read_text()).values() for k in v["keys"]}
        current=keys(DEST/"seal.json")
        assert len(current)==80 and not current.intersection(keys(Path("independent/seal.json")))
        return
    if key.startswith("normal"):
        graphs=f.paired_panel(SPECS[key])
        torch.save(dict(blocks=[dict(graph=vars(g)) for g in graphs],pools=1),DEST/f"{key}.pt")
    else:
        f.build(str(DEST/key),spec=SPECS[key],max_pools=64)


if __name__=="__main__":
    torch.set_num_threads(1)
    f.enable_strict_determinism(0)
    freeze(sys.argv[1])

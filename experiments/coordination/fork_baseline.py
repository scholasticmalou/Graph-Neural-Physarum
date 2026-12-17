"""Recover the original delivered states from the signed development fixtures."""
from pathlib import Path
import json
import sys
import numpy as np
import torch

from fork_transport import OUT, INPUTS, sha

if __name__=="__main__":
    inputs=Path(sys.argv[1])
    assert sha(inputs/"index.json")==INPUTS
    pins=json.loads((inputs/"index.json").read_bytes())["files"]
    packed={}
    for source in ("linear","micro"):
        for plan in sorted((OUT/source).glob("*.json")):
            f=inputs/(plan.stem+".pt")
            assert sha(f)==pins[plan.stem]
            record=torch.load(f,weights_only=True,map_location="cpu")
            for key,block in record["blocks"].items():
                for seed in (0,1):
                    trial=block["truth"][seed]
                    path=trial["x"]
                    prefix=f"{plan.stem}/{key}/{seed}/"
                    packed[prefix+"volume"]=(path[1]-path[0]).abs().sum(-1).numpy()
                    packed[prefix+"cost"]=trial["j"].numpy()
                    packed[prefix+"ok"]=trial["ok"].numpy()
    np.savez_compressed(OUT/"base.npz",**packed)
    (OUT/"base.json").write_text(json.dumps(dict(inputs=INPUTS,sha=sha(OUT/"base.npz"),
        script=sha(Path(__file__)),arrays=len(packed)),indent=2))

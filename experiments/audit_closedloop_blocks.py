"""Validation-only paired parameter replacements, exact four-block Shapley values."""
import json
import math
from pathlib import Path
from statistics import fmean
import sys

import torch
import validate_closedloop as v


BLOCKS = ("input", "layers", "memory", "readout")


def index(key):
    prefix = key.split(".")[0]
    if prefix in ("edge_nom", "node_nom", "edge_fault", "node_fault", "head_projection", "load_projection"):
        return 0
    return BLOCKS.index(prefix)


def intervene(seed, masks):
    w, m = (v.c.base(k, seed).state_dict() for k in ("w1", "margin"))
    assert w.keys() == m.keys()
    for mask in masks:
        model = v.c.base("w1", seed)
        model.load_state_dict({k:(m if (1 << index(k)) & mask else w)[k] for k in w})
        if mask in (0,15):
            arm = "fromM" if mask else "fromW"
            d = v.e.read(Path(f"out/{arm}{seed}/val0.json"))
            assert d["weights"] == v.a.sha256_tensors(model.state_dict())
        else:
            d = v.validation(model)
        Path(f"blocks/{seed}_{mask}.json").write_text(json.dumps(d,allow_nan=False))
        print(seed, mask, flush=True)


def outcomes(rows, ref):
    stats = {}
    for h in (0,1):
        k = f"nominal{h}"
        stats[k] = 100*fmean(math.log(x["obj"]/y["obj"]) for x,y in zip(rows[k], ref[k], strict=True))
        stats[k+"_ok"] = sum(x["ok"] for x in rows[k])
    for task in ("tight","wide"):
        for flag in ("clean","ok","relost"):
            stats[f"{task}_{flag}"] = sum(x[flag] for x in rows[task])
        stats[f"{task}_area"] = fmean(x["area"] for x in rows[task])
    return stats


def summary():
    out = {}
    for s in (0,1):
        raw = [v.e.read(Path(f"blocks/{s}_{i}.json"))["rows"] for i in range(16)]
        stats = [outcomes(row,raw[0]) for row in raw]
        values = {}
        for key in stats[0]:
            gains = {}
            for j, block in enumerate(BLOCKS):
                bit = 1 << j
                gains[block] = sum((stats[i|bit][key]-stats[i][key])/(4*math.comb(3,i.bit_count()))
                                   for i in range(16) if not (i & bit))
            assert abs(sum(gains.values())-stats[15][key]+stats[0][key]) < 1e-8
            values[key] = gains
            if key in ("wide_area","wide_ok","nominal1","tight_clean"):
                print(s,key,round(stats[0][key],3),round(stats[15][key],3),[round(x,3) for x in gains.values()])
        out[s] = dict(stats=stats, decomposition=values)
    Path("blocks/summary.json").write_text(json.dumps(out,allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    v.a.enable_strict_determinism(0)
    if sys.argv[1] == "summary":
        summary()
    else:
        intervene(int(sys.argv[1]),map(int,sys.argv[2:]))

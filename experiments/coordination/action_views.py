"""C4-A: pre-execution paired information. No response at the trial point."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path("archive/genfp_c4_action_20261217")
PROTOCOL = Path("experiments/protocols/GENFP_C4_ACTION_VALUE_2026-12-17.md")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(name, script, arrays, meta):
    ROOT.mkdir(exist_ok=True, parents=True)
    p = ROOT / (name + ".npz")
    assert all(np.isfinite(x).all() for x in arrays.values())
    np.savez_compressed(p, **arrays)
    info = dict(sha=digest(p), script=digest(Path(script)), common=digest(Path(__file__)),
                protocol=digest(PROTOCOL), **meta)
    p.with_suffix(".json").write_text(json.dumps(info, indent=2))


def views(x, candidates, hidden, margin, valid, tangent, slopes):
    """All candidate arrays are in (driver, alternative) order."""
    delta = candidates - x
    amount = delta.abs().sum(2)
    torch.testing.assert_close(amount[0], amount[1], atol=1e-9, rtol=0.)
    scale = amount.clamp_min(1e-15)
    weight = delta / scale[..., None]
    change = (delta / x.clamp_min(1e-12)).asinh()
    geom = torch.stack([amount, weight.abs().amax(2), weight.square().sum(2),
                        (weight*x).sum(2), (weight.abs()*x).sum(2),
                        change.amax(2), change.amin(2)], -1)
    angular = torch.stack([(weight[1]-weight[0]).abs().sum(1),
                           (weight[1]*weight[0]).sum(1)], 1)
    # Distinguish the resources receiving and releasing equal aggregate amounts.
    pooled = torch.cat([(v[..., None]*hidden).sum(2) for v in (weight, weight.abs())], -1)
    def minimum(v):
        return v.masked_fill(~valid, torch.inf).amin(-1).masked_fill(~valid.any(1), 0.)
    def avg(v):
        return v.masked_fill(~valid, 0.).sum(-1)/valid.sum(1).clamp_min(1)
    def soft(v):
        return v/torch.hypot(v, torch.ones_like(v))
    m, n = soft(margin), soft(tangent)
    risk = (-m/.02).masked_fill(~valid, -torch.inf)
    risk = torch.where(valid.any(1, True), risk, 0.).softmax(1)*valid
    service = torch.stack([slopes, minimum(n), avg(n), avg((-n).relu()),
                           avg((n<0).double()), ((n-m)*risk).sum(2),
                           avg((m-n).relu()), avg((n-m).relu()),
                           avg((n<0).double()*(m>=0)), avg((n>=0).double()*(m<0))], -1)
    def pair(v):
        return torch.cat((v[0], v[1]-v[0]), 1)
    return dict(A=torch.cat([pair(geom), angular], 1), H=pair(pooled), R=pair(service))

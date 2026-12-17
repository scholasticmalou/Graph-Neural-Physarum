"""Inspect the initially tiny arithmetic discrepancy in the zero-slot replay."""

import argparse
from pathlib import Path

import numpy as np
import torch

from benchmark_np_water_anchors import ANCHORS, anchor_loss
from run_neural_physarum_v2 import GRAD_CLIP, LEARNING_RATE, WEIGHT_DECAY
from src.determinism import enable_strict_determinism
from src.genfp_boundary_head import BoundaryMean
from src.genfp_water_load_observation import WaterLoadMean
from train_genfp_boundary_heads import WaterCase, initial_reference, load_panels


def max_delta(a, b):
    return max(((x-y).detach().abs().max().item() for x,y in zip(a,b,strict=True)), default=0.)


def run(panels):
    torch.set_num_threads(1)
    enable_strict_determinism(3)
    ds, _, _, _ = load_panels(panels, "cpu")
    a, b = ds["train"]
    order = np.random.default_rng(7121).permutation(64)
    base, zero = BoundaryMean(metadata=False).double(), WaterLoadMean(enabled=False).double()
    zero.load_state_dict(base.state_dict(), strict=False)
    params = list(base.parameters())
    expanded = list(zero.parameters())
    shared = expanded[:-1]
    assert expanded[-1] is zero.load_projection.weight
    opts = [torch.optim.AdamW(m.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY) for m in (base,zero)]
    for j, (g, ids) in enumerate((g, ids) for ids in np.split(order, 8) for g in (a,b)):
        c = WaterCase(g.slice(ids))
        reference = initial_reference(c.graph)
        states = []
        for m, opt in zip((base,zero),opts,strict=True):
            opt.zero_grad(set_to_none=True)
            path = c.trace(m).shares
            y = torch.stack([c.score(path[t])["total"] for t in ANCHORS])
            states.append(path[-1])
            anchor_loss(y/reference).backward()
        forward = max_delta(states[:1], states[1:])
        raw = max_delta([x.grad for x in params], [x.grad for x in shared])
        norms = [torch.nn.utils.clip_grad_norm_(p, GRAD_CLIP) for p in (params,expanded)]
        clipped = max_delta([x.grad for x in params], [x.grad for x in shared])
        for opt in opts:
            opt.step()
        delta = max_delta(params,shared)
        print(j+1, f"forward={forward:.3e} raw_grad={raw:.3e} "
              f"global_norm_delta={(norms[0]-norms[1]).abs().item():.3e} "
              f"clipped_grad={clipped:.3e} post_step={delta:.3e}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panels", type=Path, required=True)
    run(p.parse_args().panels)

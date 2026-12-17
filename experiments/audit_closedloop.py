"""Frozen rollout audit: measure empirical violations, not stochastic batch logs."""
import json
import math
import sys
from pathlib import Path
from time import monotonic, sleep

import torch
import validate_closedloop as v

c, e = v.c, v.e


@torch.no_grad()
def audit(arm, seed, head, ep):
    m = v.candidate(arm, seed, ep)
    ids = torch.arange(64)
    block = c.a.blocks("train")[head]
    nominal = c.t.nominal(c.normal("train")[head], ids)
    data = {}
    for task in ("nominal", "tight", "wide"):
        batch = nominal if task == "nominal" else c.a.case(block, ids, task)
        ref = torch.load(f"cache/{seed}_{head}_{task}.pt", weights_only=True)["y"]
        y = c.result(m, batch)
        z = c.excess(y, ref)
        assert torch.isfinite(z).all()
        rec = dict(excess=z.mean().item(), active=int(z.count_nonzero()), n=z.numel())
        if task == "nominal":
            rec.update(cost_pct=100*math.expm1(float((y/ref).log().mean())),
                       logdiff=(y/ref).log().tolist())
        else:
            depth = y.amax(-1)
            served = depth <= e.TOL
            target = ref.amax(-1) <= e.TOL
            rec.update(ok=int(served[:, -1].sum()), area=float(depth.sum(1).mean()),
                       relost=int((served.any(1) & ~served[:, -1]).sum()),
                       lost_served_steps=int((target & ~served).sum()),
                       extra_served_steps=int((served & ~target).sum()))
        if ep == 0 and ((task == "nominal") == (arm == "fromW")):
            torch.testing.assert_close(y, ref, rtol=1e-9, atol=1e-9)
        data[task] = rec
    payload = dict(epoch=ep, seed=seed, head=head, arm=arm, sha=c.a.sha256_tensors(m.state_dict()), tasks=data)
    Path(f"out/{arm}{seed}/train{head}_{ep}.json").write_text(json.dumps(payload, allow_nan=False))
    print(arm, seed, head, ep, [r["active"] for r in data.values()], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    c.a.enable_strict_determinism(0)
    arm, seed, h = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    tic = monotonic()
    for ep in c.EPOCHS:
        while not Path(f"out/{arm}{seed}/e{ep}.pt").exists():
            if monotonic()-tic > 1800:
                raise RuntimeError("audit checkpoint timeout")
            sleep(3)
        audit(arm, seed, h, ep)

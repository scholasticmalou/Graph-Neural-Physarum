"""Recovery upper bound for the nonnegative slack parameterization, not an inference policy."""
from pathlib import Path
import argparse
import numpy as np
from .decision_audit import C, GAMMA
from .report_c3 import save


def bound(path, horizon=15):
    with np.load(path) as data:
        ids = np.flatnonzero(data["feasible"])
        h = data["h"][ids]
    direct = np.diagonal(h, axis1=1, axis2=2).copy()[:, :C]
    idx = np.arange(h.shape[1])
    h[:, idx, idx] = 0.
    def needs(x):
        return GAMMA*(1+(h[:, :C]@x[:, :, None])[:,:,0])/direct
    x = np.ones(h.shape[:2])
    first = np.full(len(x), -1)
    for t in range(horizon+1):
        req = needs(x)
        # Any still deficient link on this lower path must have stayed at full power.
        assert np.all(np.where(req > x[:, :C]+1.e-12, x[:, :C]==1., True))
        possible_rate = np.log2(1+GAMMA/req)
        ok = np.min(possible_rate,axis=1) >= 1.5-1.e-8
        first[(first < 0) & ok] = t
        if t < horizon:
            x[:, :C] = np.minimum(x[:, :C],req)
            x[:, C:] = 0.
    return [dict(draw=i, first_possible=t, cap_rate=r) for i,t,r in
            zip(ids,first,possible_rate.min(1))]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("path", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    rows = bound(args.path)
    print("ceiling",sum(r["first_possible"]>=0 for r in rows),"/",len(rows))
    save(args.output,rows)

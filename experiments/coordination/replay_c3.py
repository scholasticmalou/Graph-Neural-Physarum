"""Post hoc audit of the archived C3 trajectories; no learned weights touched."""

from pathlib import Path
import sys
import numpy as np

from .decision_audit import C, TARGET, GAMMA
from .report_c3 import save

TOL = TARGET-1e-8


def main(root):
    folder = root/"evaluation"
    with np.load(root/"data"/"test.npz") as panel:
        ids, stage, x = (panel[k] for k in ("ids", "stage", "p"))
        h = panel["h"][ids]
        valid = panel["feasible"][ids]
    i = np.arange(h.shape[-1])
    diag = h[:, i, i].copy()
    h[:, i, i] = 0.
    interference = 1+(h@x[..., None])[..., 0]
    v = diag/(diag+interference)
    c = (h.transpose(0, 2, 1)@(1/interference[..., None]))[..., 0]
    score = (v-c)/(v+c)
    d = np.maximum(score, 0)*(1-x)+np.minimum(score, 0)*x
    d *= 10/np.maximum(10, abs(d).sum(1, keepdims=True))
    inactive = d == 0

    def rates(p):
        return np.log2(1+diag*p/(1+(h@p[..., None])[..., 0]))

    records = []
    for arm in ("now_scale", "post_scale", "now_write", "post_write"):
        for seed in (0, 1):
            with np.load(folder/f"{arm}_{seed}_orig.npz") as file:
                p = file["power"]
            assert np.array_equal(p[:, 0], x)
            r = np.log2(1+diag[:, None]*p/(1+p@h.transpose(0, 2, 1)))
            legal = r[:, :, :C].min(2) >= TOL
            first = legal.argmax(1)
            hit = p[np.arange(len(x)), first]
            frozen = np.where(inactive, x, hit)
            lost = rates(frozen)[:, :C].min(1) < TOL
            mov = abs(x-hit)
            unmet = ((r[:, -1, :C] < TOL).sum(1))
            delta = p[:, 1]-x
            same = d*delta >= 0
            keep = np.clip(delta, np.minimum(0,d), np.maximum(0,d))
            parts = dict(idle=np.where(inactive, delta, 0.),
                         opposite=np.where(~same, delta, 0.),
                         excess=np.where(same & ~inactive, delta-keep, 0.), inside=keep)
            np.testing.assert_allclose(sum(parts.values()), delta, atol=1e-10)
            # Resolve the sign of the worst receiver's power slack by action component.
            first_m = p[:, 1, :C] - GAMMA*(1+(h[:, :C]@p[:, 1, :, None])[..., 0])/diag[:, :C]
            worst = first_m.argmin(1)
            k = -GAMMA*h[np.arange(len(h)), worst]/diag[np.arange(len(h)), worst, None]
            k[np.arange(len(h)), worst] = 1
            data = {key:(k*part).sum(1) for key, part in parts.items()}
            starts = x[:, :C]-GAMMA*interference[:, :C]/diag[:, :C]
            np.testing.assert_allclose(starts[np.arange(len(h)), worst]+sum(data.values()),
                                       first_m.min(1), atol=1e-10)
            idx = np.stack(list(data.values())).argmin(0)
            fix = {key:rates(p[:, 1]-part)[:, :C].min(1) >= TOL for key, part in parts.items()}
            only = rates(x+keep)[:, :C].min(1) >= TOL
            for j in np.flatnonzero(valid):
                records.append(dict(arm=arm, seed=seed, stage="ABC"[stage[j]], draw=ids[j],
                    first=first[j] if legal[j].any() else 16, ok1=int(legal[j,1]),
                    ok15=int(legal[j,-1]), bad15=unmet[j], worst1=max(0,TARGET-r[j,1,:C].min()),
                    restored_initial_zeros_loses=int(lost[j]),
                    hit_idle_move=(inactive[j]*mov[j]).sum(), hit_move=mov[j].sum(),
                    idle_count=int((inactive[j] & (mov[j] > 1e-8)).sum()),
                    tight=int(starts[j,worst[j]] <= 1e-9), dominant=list(data)[idx[j]],
                    inside_only=int(only[j]), **{f"without_{k}":int(v[j]) for k,v in fix.items()},
                    **{f"slack_{k}":v[j] for k,v in data.items()}))
    save(folder/"attribution.csv", records)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

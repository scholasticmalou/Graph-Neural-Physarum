"""Freeze first-step support or forbid sign reversal on the original C3 policies."""
import argparse
from pathlib import Path
import numpy as np
import torch

from .evaluate_c3 import OUT, models, metrics, save, replay
from .train_c3 import dataset
from .prepare_c3 import DATA
from .policy_c3 import Wireless, STEPS


@torch.no_grad()
def run(h, start, net, arm, mode):
    scene = Wireless(h)
    p, memory = start, None
    positions, actions, rates = [p], [], []
    obs = scene.observe(p)
    rates.append(obs[1])
    for t in range(STEPS):
        offer, memory, d = scene.decision(p, obs, arm, net, memory)
        if not t:
            initial = d != 0
        allow = initial if mode in ("first", "both") else torch.ones_like(initial)
        if mode in ("align","both"):
            allow = allow & ((offer-p)*d >= 0)
        p = torch.where(allow, offer, p)
        obs = scene.observe(p)
        positions.append(p)
        rates.append(obs[1])
        actions.append(d)
    return [torch.stack(q, 1).cpu().numpy() for q in (rates, positions, actions)]


def first(flag):
    return np.where(flag.any(1), flag.argmax(1)+1, STEPS+1)


def main(ref):
    OUT.mkdir(exist_ok=True)
    nets = models()
    g, ids, x = dataset("test", "cuda")
    h = g[ids]
    array = h.cpu().numpy()
    rows = []
    with np.load(DATA/"test.npz") as file:
        meta = [dict(draw=i, stage="ABC"[j], possible=int(file["feasible"][i]))
                for i,j in zip(file["ids"],file["stage"])]
    for (arm,seed), net in nets.items():
        for mode in ("normal", "first", "align", "both"):
            r, p, d = run(h, x, net, arm, mode)
            if mode == "normal":
                with np.load(ref/f"{arm}_{seed}_orig.npz") as fp:
                    np.testing.assert_allclose(fp["power"], p, rtol=1e-9, atol=1e-9)
            replay(array, p, r)
            fields = metrics(r,p,d)
            idle = d[:, :1] == 0
            fields["entered"] = first(np.any(idle & (d != 0),axis=2))
            fields["used"] = first(np.any(idle & (abs(np.diff(p, axis=1)) > 1e-8),axis=2))
            if mode in ("first", "both"):
                assert fields["used"].min() > STEPS
            for j, label in enumerate(meta):
                rows.append(dict(**label,arm=arm,seed=seed,variant=mode,
                                 **{k:float(v[j]) for k,v in fields.items()}))
    save("refresh.csv", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("ref", type=Path)
    main(cli.parse_args().ref)

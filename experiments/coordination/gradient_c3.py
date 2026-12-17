"""Differentiate the same E0 trajectory; no optimizer or fitting."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from .policy_c3 import Coordinator, STEPS, Wireless, execute, loss_parts, limit
from .report_c3 import save
from .train_c3 import BATCH, initial_hash


def gradients(h, initial, seed, side, root):
    torch.manual_seed(seed)
    net = Coordinator().double()
    config = json.loads((root/"runs"/f"now_{side}_{seed}"/"history.json").read_text())
    assert initial_hash(net) == config["config"]["init"]
    scene = Wireless(h)
    points = [initial]
    obs = scene.observe(initial)
    rates = [obs[1]]
    memory = None
    scores, plans = [], []
    for _ in range(STEPS):
        x = points[-1]
        plan = scene.proposal(x, obs)
        d = plan[0]
        b = scene.price(obs[2], (scene.k@d[..., None])[..., 0], False)
        z, memory = net(scene.inputs(x, obs, plan, b), memory)
        z.retain_grad()
        scores.append(z)
        plans.append(d)
        p = x+limit(execute(x, d, z, side == "write"))
        p.retain_grad()
        points.append(p)
        obs = scene.observe(p)
        rates.append(obs[1])
    loss_parts(torch.stack(rates, 1)).sum().backward()
    adj = torch.stack([p.grad for p in points[1:]])
    grad = torch.stack([z.grad for z in scores])
    d = torch.stack(plans)
    expected = adj*.5 if side == "write" else adj*.25*d
    torch.testing.assert_close(grad, expected, rtol=1e-10, atol=1e-10)
    return (torch.stack(points).detach(), d.detach(), adj, grad,
            float(torch.sqrt(sum(v.grad.square().sum() for v in net.parameters()))))


def main(root):
    torch.set_num_threads(1)
    rows = []
    for seed in (0,1):
        with np.load(root/"data"/"train.npz") as data:
            idx = np.random.default_rng(1731100+seed).permutation(len(data["ids"]))[:BATCH]
            h = torch.from_numpy(data["h"][data["ids"][idx]])
            x = torch.from_numpy(data["p"][idx])
        a = gradients(h, x, seed, "scale", root)
        b = gradients(h, x, seed, "write", root)
        for left, right in zip(a[:3], b[:3]):
            torch.testing.assert_close(left, right)
        for side, (p, d, adj, g, norm) in zip(("scale","write"), (a,b)):
            weight = g.square()/g.square().sum()
            rows.append(dict(seed=seed, executor=side, parameter_norm=norm,
                             adj_norm=float(adj.norm()), score_norm=float(g.norm()),
                             exact_zero=float(weight[d == 0].sum()),
                             small_move=float(weight[d.abs() < .01].sum()),
                             low_power=float(weight[p[:-1]<.01].sum()),
                             first_half=float(weight[:7].sum()),
                             top_graph=float(weight.sum(dim=(0,2)).max())))
    print(rows)
    save(root/"evaluation"/"e0.csv", rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

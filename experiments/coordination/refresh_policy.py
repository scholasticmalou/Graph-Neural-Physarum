"""Continuously refreshed coordinate capabilities, without post-action repair."""
import torch

from .policy_c3 import STEPS, Wireless, limit, mv


class Refresh(Wireless):
    def capacity(self, x, obs, kind):
        if kind == "stock":
            return x
        if kind != "slack":
            raise ValueError(kind)
        return torch.cat((obs[2].relu(), x[:, self.count:]), dim=1)

    def decide(self, x, obs, mode, model, memory, swap=False):
        kind, timing, rule = mode.split("_")
        capacity = self.capacity(x, obs, kind)
        d = -limit(capacity)
        i = obs[0]
        v = self.direct/(self.direct+i)
        c = mv(self.cross.transpose(1, 2), i.reciprocal())
        m = obs[2]
        b = self.price(m, mv(self.k, d), (timing == "post") != swap)
        if rule == "net":
            features = self.inputs(x, obs, (d, v, c), b)
            score, memory = model(features, memory)
            use = score.sigmoid()
        elif rule == "load":
            use = c/(v+c)
        elif rule == "price":
            use = c/(v+c)*(.5-.5*b/(b.abs()+1/self.count))
        elif rule == "half":
            use = .5
        elif rule == "all":
            use = 1.
        else:
            raise ValueError(rule)
        return x-limit(capacity*use), memory, d


def roll(h, x, mode, model=None, steps=STEPS, trace=False, swap=False):
    scene = Refresh(h)
    memory = None
    obs = scene.observe(x)
    rates, positions, proposals = [obs[1]], [x], []
    for _ in range(steps):
        x, memory, d = scene.decide(x, obs, mode, model, memory, swap=swap)
        obs = scene.observe(x)
        rates.append(obs[1])
        if trace:
            positions.append(x)
            proposals.append(d)
    rates = torch.stack(rates, 1)
    return (rates, torch.stack(positions, 1), torch.stack(proposals, 1)) if trace else rates

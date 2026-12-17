"""C3-E: send the receiver's finite relative benefit, not unweighted exposure."""
import torch

from .refresh_policy import Refresh
from .policy_c3 import STEPS, mv, limit


def importance(rate):
    return 1-torch.log2(1+torch.exp2(-rate))


def step(scene, x, obs, mode, net, memory, swap, uniform):
    kind, when, rule = mode.split("_")
    cap = scene.capacity(x, obs, "slack")
    d = -limit(cap)
    i, r, m = obs
    v = scene.direct/(scene.direct+i)
    weight = 1. if uniform else importance(r)
    c = mv(scene.cross.transpose(1,2), weight/i)
    b = scene.price(m, mv(scene.k,d), (when=="post") != swap)
    if rule == "net":
        features = scene.inputs(x, obs, (d,v,c), b)
        score, memory = net(features,memory)
        fraction = score.sigmoid()
    elif rule == "price":
        fraction = c/(v+c)*(.5-.5*b/(b.abs()+1/scene.count))
    elif rule == "load":
        fraction = c/(v+c)
    else:
        raise ValueError(rule)
    return x-limit(cap*fraction),memory,d


def run(h, x, mode, net=None, steps=STEPS, trace=False, swap=False, uniform=False):
    scene = Refresh(h)
    obs = scene.observe(x)
    memory = None
    powers, rates, plans = [x],[obs[1]],[]
    for _ in range(steps):
        x,memory,d = step(scene,x,obs,mode,net,memory,swap,uniform)
        obs = scene.observe(x)
        rates.append(obs[1])
        if trace:
            powers.append(x)
            plans.append(d)
    rates = torch.stack(rates,dim=1)
    return (rates,torch.stack(powers,1),torch.stack(plans,1)) if trace else rates

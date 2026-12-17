"""C3 shared wireless response, one recurrent readout and two execution permissions."""

import torch
from torch import nn

from .decision_audit import C, TARGET, GAMMA
from .action_space import BUDGET

ARMS = ("now_scale", "post_scale", "now_write", "post_write")
CONTROLS = ("stay", "half", "ray", "now_rule", "post_rule")
STEPS = 15


def mv(a, x):
    return torch.bmm(a, x.unsqueeze(-1)).squeeze(-1)


def limit(d):
    return d * (BUDGET/d.abs().sum(-1, keepdim=True).clamp_min(BUDGET))


def compress(x, scale=1.):
    return x * (x.square()+scale**2).rsqrt()


class Wireless:
    """Transmitters and receivers share pairing indices. No feasibility oracle."""

    def __init__(self, h, count=C):
        self.count = count
        self.direct = h.diagonal(dim1=1, dim2=2)
        self.cross = h - torch.diag_embed(self.direct)
        self.u = GAMMA/self.direct[:, :count]
        self.k = -self.u[..., None]*self.cross[:, :count, :]
        self.k.diagonal(dim1=1, dim2=2).fill_(1)
        self.mask = torch.zeros_like(self.direct)
        self.mask[:, :count] = 1.

    def observe(self, x):
        interference = 1+mv(self.cross, x)
        rate = torch.log1p(self.direct*x/interference) / 0.6931471805599453
        margin = x[:, :self.count] - self.u*interference[:, :self.count]
        return interference, rate, margin

    def proposal(self, x, obs):
        i = obs[0]
        v = self.direct/(self.direct+i)
        c = mv(self.cross.transpose(1, 2), i.reciprocal())
        s = (v-c)/(v+c)
        d = limit(s.relu()*(1-x) - (-s).relu()*x)
        return d, v, c

    def price(self, m, response, post):
        # Same two operator calls in each arm. No other preview channel.
        z = m + float(post)*response
        w = torch.softmax(-z/.01, dim=1)
        return mv(self.k.transpose(1, 2), w)

    def inputs(self, x, obs, plan, b):
        i, rates, m = obs
        d, v, c = plan
        low = m.amin(1, keepdim=True)
        short = (TARGET-rates[:, :self.count]).relu()
        own = torch.nn.functional.pad(m, (0, x.size(1)-self.count))
        global_info = (compress(low, .1), short.mean(1, True), short.amax(1, True),
                       rates.mean(1, True)/3, d.abs().mean(1, True))
        return torch.stack([
            x, self.mask, self.direct.log1p()/8, i.log()/6, rates/4,
            v, c.log1p(), compress(own, .1), d, compress(b, .02),
            torch.asinh(b*50)/6, compress(d*b, .01),
            *(value.expand_as(x) for value in global_info)
        ], -1)

    def decision(self, x, obs, arm, model, memory, mute=False, swap=False):
        if arm == "stay":
            return x, None, None
        m = obs[-1]
        plan = self.proposal(x, obs)
        d = plan[0]
        if arm == "half":
            return x+d/2, None, d
        response = mv(self.k, d)
        if arm == "ray":
            cap = torch.where(response < 0, m.clamp_min(0)/(-response).clamp_min(1e-30), 1.)
            alpha = cap.amin(1, True).clamp_max(1.)
            alpha = torch.where((obs[1][:, :self.count] >= TARGET-1e-8).all(1, True), alpha, 1.)
            return x + alpha*d, None, d
        b = self.price(m, response, arm.startswith("post") != swap)
        if arm.endswith("rule"):
            move = ((x+d/2+.5*b/(b.abs()+1/self.count)).clamp(0, 1)-x)
        else:
            score, memory = model(self.inputs(x, obs, plan, b), memory)
            move = execute(x, d, score, arm.endswith("write"))
        if mute:
            move = move.masked_fill(d == 0, 0.)
        return x+limit(move), memory, d


def execute(x, d, score, write):
    if write:
        # At exactly zero on a bound, clamp keeps the inward derivative.
        delta = d/2+.5*score.tanh()
        return delta.clamp(min=-x, max=1-x)
    return score.sigmoid()*d


class Coordinator(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(17, width), nn.SiLU())
        self.memory = nn.GRUCell(width, width)
        self.read = nn.Sequential(nn.Linear(width+17, width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def forward(self, features, memory):
        a = features.flatten(0, 1)
        h = self.memory(self.encode(a), memory)
        return self.read(torch.cat((h, a), dim=1)).view(features.shape[:2]), h


def trajectory(h, x, arm, model=None, steps=STEPS, mute=False, swap=False, trace=False):
    scene = Wireless(h)
    memory = None
    obs = scene.observe(x)
    rates, positions, proposals = [obs[1]], [x], []
    for _ in range(steps):
        x, memory, d = scene.decision(x, obs, arm, model, memory, mute=mute, swap=swap)
        obs = scene.observe(x)
        rates.append(obs[1])
        if trace:
            positions.append(x)
            proposals.append(torch.zeros_like(x) if d is None else d)
    rates = torch.stack(rates, 1)
    return (rates, torch.stack(positions, 1), torch.stack(proposals, 1)) if trace else rates


def loss_parts(rates):
    q = (1.52 - rates[:, 1:, :C]).relu()
    service = 4*q.mean(-1) + q.topk(5, dim=-1).values.mean(-1)
    efficiency = -rates[:, 1:].mean(-1)/3
    return torch.stack([.5*(term.mean()+term[:, -1].mean()) for term in (service, efficiency)])

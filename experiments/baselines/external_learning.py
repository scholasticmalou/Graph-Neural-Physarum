"""Independent CDU (wireless long paper) and PDL algorithms, with task-defined physical maps."""
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn


@contextmanager
def frozen(net):
    previous = [p.requires_grad for p in net.parameters()]
    net.requires_grad_(False)
    try:
        yield
    finally:
        for p, old in zip(net.parameters(),previous,strict=True):
            p.requires_grad_(old)


class PolynomialBlock(nn.Module):
    """Three degree-two graph filters and a scalar readout shared over vertices."""
    def __init__(self, channels, width=64):
        super().__init__()
        self.filters = nn.ModuleList(nn.Linear(3*d,width,bias=False) for d in (channels,width,width))
        self.out = nn.Linear(width,1)

    def forward(self, graph, z):
        for layer in self.filters:
            near = graph.shift@z
            z = nn.functional.leaky_relu(layer(torch.cat([z,near,graph.shift@near],-1)))
            z = z.masked_fill(~graph.valid[...,None],0.)
        return self.out(z).squeeze(-1).masked_fill(~graph.valid,0.)


def lagrangian(result, multiplier):
    return result.cost+(multiplier*result.violation).sum(1)


@dataclass
class Reading:
    cost: torch.Tensor
    service: torch.Tensor
    violation: torch.Tensor


def perturb(z, std):
    return z+std*torch.randn_like(z) if std else z


class CDU(nn.Module):
    def __init__(self, extra=0):
        super().__init__()
        self.primal = nn.ModuleList(PolynomialBlock(3+extra) for _ in range(4))
        self.dual = nn.ModuleList(PolynomialBlock(3+extra) for _ in range(6))
        self.register_buffer("mu",torch.zeros(4))
        self.register_buffer("nu",torch.zeros(6))

    @staticmethod
    def features(g,x,lam):
        return torch.cat([torch.stack([x,lam,g.threshold],-1),g.static],-1)

    def propose(self,g,lam,noise=0.):
        seq = [torch.zeros_like(lam)]
        for k,net in enumerate(self.primal):
            z = seq[-1]+net(g,self.features(g,seq[-1],lam))
            seq.append(g.activate(perturb(z,noise*(3-k)/3)))
        return seq

    def forward(self,g,lam,noise=0.):
        if not g.constraint.any(1).all():
            raise ValueError("A service-free problem has no CDU multiplier")
        lam = lam.masked_fill(~g.constraint,0.)
        history = []
        for i in range(7):
            x = self.propose(g,lam,noise)[-1]
            y = g.measure(x)
            history.append((x,lam,y))
            if i<6:
                step = self.dual[i](g,self.features(g,y.service,lam))
                lam = perturb(lam+step,noise*(5-i)/5).relu().masked_fill(~g.constraint,0.)
        return history


def optimizers(net):
    return (torch.optim.Adam(net.primal.parameters(),lr=1.e-4),
            torch.optim.Adam(net.dual.parameters(),lr=1.e-5))


def update(loss, params, opt):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(params,float("inf"),error_if_nonfinite=True)
    if not loss.isfinite() or not norm>0:
        raise ArithmeticError("No finite learning signal")
    opt.step()
    return float(norm)


def cdu_step(net,g,opt,primal):
    """One small-batch graph update. Four multiplier batches, mixed 1:2:1."""
    if primal:
        with torch.no_grad():
            draws = net(g,g.random_multiplier())
            sampled = draws[torch.randint(1,7,()).item()][1]
        classic = g.ascent_sample()
        if classic.requires_grad:
            raise AssertionError("DA sample must be detached")
        samples = (sampled,g.random_multiplier(1.),g.random_multiplier(1.),classic)
        values = []
        for lam in samples:
            seq = net.propose(g,lam,noise=.01)
            values.append(torch.stack([lagrangian(g.measure(z),lam) for z in seq]))
        value = torch.cat(values,1)
        residual = (value[1:]-1.05*value[:-1]).mean(1)
        loss = value[-1].mean() + net.mu@residual
        norm = update(loss,net.primal.parameters(),opt[0])
        meta = net.mu
    else:
        # The primal weights are constants; the response to lambda remains differentiable.
        with frozen(net.primal):
            seq = net(g,g.random_multiplier(),noise=.01)
            magnitude = torch.stack([v.violation.relu().norm(dim=1) for z,l,v in seq])
            residual = (magnitude[1:]-.8*magnitude[:-1]).mean(1)
            x,lam,result = seq[-1]
            loss = -lagrangian(result,lam).mean() + net.nu@residual
            norm = update(loss,net.dual.parameters(),opt[1])
        meta = net.nu
    with torch.no_grad():
        meta.add_(residual,alpha=.001).clamp_min_(0.)
    return dict(loss=float(loss.detach()),grad=norm,meta=meta.tolist(),
                constraints=residual.detach().tolist())


class MultiplierSamples:
    def random_multiplier(self,scale=10.):
        return scale*torch.rand_like(self.threshold)*self.constraint

    def ascent_sample(self):
        """Tiny classical dual-ascent sample; two primal gradient steps per outer move."""
        lam = self.random_multiplier()
        z = torch.zeros_like(lam)
        for _ in range(2):
            for _ in range(2):
                z = z.detach().requires_grad_()
                y = self.measure(self.activate(z))
                grad, = torch.autograd.grad(lagrangian(y,lam).sum(),z)
                z = z.detach()-.1*grad/grad.abs().amax(1,True).clamp_min(1.e-10)
            with torch.no_grad():
                lam = (lam+.1*self.measure(self.activate(z)).violation).relu()*self.constraint
        return lam.detach()


def primal_loss(cost,residual,dual,rho,equality):
    penalty = residual if equality else residual.relu()
    return (cost+(residual*dual.detach()+.5*rho*penalty.square()).sum(1)).mean()


def dual_target(old,residual,rho,equality):
    target = old+rho*residual
    if not equality:
        target = target.relu()
        residual = torch.maximum(residual,-old/rho)
    return target.detach(),float(residual.detach().abs().amax())


def penalty_update(rho,current,previous,alpha=2.,tau=.5,maximum=1.e5):
    return min(maximum,alpha*rho) if previous is not None and current>tau*previous else rho

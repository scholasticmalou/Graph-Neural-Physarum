"""A physical functional is public context, not a name identifying a dataset."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

from .genfp_functional import TransportPair, drive_features
from .genfp_response import Equilibrium


@dataclass(frozen=True)
class GoalPair(TransportPair):
    power_weight: torch.Tensor


class FunctionalState(Equilibrium):
    """The nodal coefficients already include the normalization of the potential cost."""
    def slope(self, pulse, delta):
        power = (self.state.q*self.transport.drop).sum(1)
        change = delta.q*self.transport.drop+self.state.q*self.response.drop(delta.p)
        a = self.transport.power_weight
        return (a*change.sum(1)/power.clamp_min(1.e-20)
                +(1-a)*(self.cost_weights*delta.p).sum(1))


def condition(eq, power_weight, nodal):
    a = torch.as_tensor(power_weight,device=eq.state.q.device,dtype=eq.state.q.dtype)
    a = a.expand(len(eq.state.q))
    if nodal.shape != eq.state.p.shape or not ((a>=0)&(a<=1)).all():
        raise ValueError("Expected nodal cost coefficients and one power weight per graph")
    pair = eq.transport
    fields = GoalPair(pair.flux,pair.drop,pair.reference_flux,pair.reference_drop,a)
    return FunctionalState(eq.top,eq.service,eq.state,fields,eq.response,eq.passive,nodal)


class ModulatedDrive(nn.Module):
    """Only the second half of the residual features sees a functional coefficient."""
    def __init__(self, drive, early):
        super().__init__()
        self.prior = drive.requires_grad_(False)
        self.early = early
        self.residual = nn.Sequential(nn.Linear(4,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self,fields,x,valid):
        z,r = drive_features(fields,x,valid)
        hidden = F.silu(self.residual[0](z))
        if self.early:
            a = 2*fields.power_weight-1
            common, contrast = hidden.chunk(2,-1)
            hidden = torch.cat((common,contrast*a[:,None,None]),-1)
        b = self.prior.net(z)+self.residual[2](hidden)
        return (3*r*b.squeeze(-1).tanh()).masked_fill(~valid,0.)

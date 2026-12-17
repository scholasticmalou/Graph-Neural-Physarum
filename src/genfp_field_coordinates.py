"""Alternative field coordinates for the functional residual, not the frozen prior."""
import torch
from torch import nn
from torch.nn import functional as F

from .genfp_functional import drive_features

EPSILON = 1.e-8
COORDINATES = ("separate", "shared", "signed")


def field_coordinates(fields, x, valid, mode):
    """Return residual input, original prior input and the unmodified mixing amplitude."""
    if mode not in COORDINATES:
        raise ValueError(mode)
    z, r = drive_features(fields, x, valid)
    if mode == "separate":
        return z, z, r
    q, d, q0, d0 = (a.masked_fill(~valid, 0.) for a in
                     (fields.flux, fields.drop, fields.reference_flux, fields.reference_drop))
    energy = torch.stack(((q*d).abs(), (q0*d0).abs(), ((q-q0)*(d-d0)).abs()), -1)
    total = energy.sum(-1)
    mass = x.masked_fill(~valid, 1.)
    mean = (total/mass).sum(1,True)/valid.sum(1,True)
    scale = mass*mean
    denominator = total+scale
    norm = energy/denominator.masked_fill(denominator==0,1.)[...,None]
    if mode == "signed":
        e,h,f = energy.unbind(-1)
        signed_scale = total+EPSILON*scale
        chi = (e-h-f)/signed_scale.masked_fill(signed_scale==0,1.)
        norm = torch.cat((chi[...,None],norm[...,1:]),-1)
    residual = torch.cat((norm,z[...,3:]),-1).masked_fill(~valid[...,None],0.)
    return residual,z,r


class FieldDrive(nn.Module):
    """Reuse the two U8 networks exactly, changing only the trainable one's inputs."""
    def __init__(self, drive, mode):
        super().__init__()
        if not drive.early or mode not in COORDINATES:
            raise ValueError("U10 requires the U8 Early functional modulation")
        self.prior = drive.prior
        self.residual = drive.residual
        self.mode = mode

    def parts(self,fields,x,valid):
        z, prior_input, r = field_coordinates(fields,x,valid,self.mode)
        hidden = F.silu(self.residual[0](z))
        common, contrast = hidden.chunk(2,-1)
        c = 2*fields.power_weight-1
        residual = self.residual[2](torch.cat((common,contrast*c[:,None,None]),-1))
        prior = self.prior.net(prior_input)
        return prior.squeeze(-1), residual.squeeze(-1), r

    def forward(self,fields,x,valid):
        prior,residual,r = self.parts(fields,x,valid)
        return (3*r*(prior+residual).tanh()).masked_fill(~valid,0.)

"""Graph-local adaptation of feasible, continuous material shares."""

from dataclasses import dataclass, replace
import math

import torch
from torch import nn
from torch.nn import functional as F

from .box_softmax import box_softmax
from .hanoi_hydraulics import WaterNetworkBatch
from .physical_observables import (
    NODE_DIM, OBSERVATION_ENCODINGS, PERTURB_DIM, PRESSURE_DIM, STATE_DIM,
    hydraulic_batch, observe, prepare_topology,
)


def uniform_native_shares(chart):
    """Use a uniform native design, with the same box and budget as the rollout."""
    weights = torch.where(chart.edge_mask, chart.lengths.double(), 1.0)
    return box_softmax(weights.log(), chart)


def _mlp(in_features, width, out_features):
    return nn.Sequential(nn.Linear(in_features, width), nn.SiLU(), nn.Linear(width, out_features))


BACKBONES = ("gnn", "physprop")
PHYSPROP_MODES = ("full", "monopole", "frozen_medium")
PHYSPROP_SIGNALS = ("nominal", "fault_delta")
FAULT_READOUTS = ("replace", "concat", "action")


@dataclass(frozen=True)
class PropagationMedium:
    incidence: torch.Tensor
    weight: torch.Tensor
    degree: torch.Tensor
    laplacian: torch.Tensor
    boundary: torch.Tensor
    node_mask: torch.Tensor

    @classmethod
    def construct(cls, topology, weight, boundary):
        incidence = topology.full_incidence(torch.float64)
        weight = torch.where(topology.edge_mask, weight.double(), 0.0)
        boundary = torch.where(topology.node_mask, boundary.double(), 0.0)
        valid = torch.isfinite(weight) & (weight > 0)
        if not (valid | ~topology.edge_mask).all():
            raise ValueError("Physical propagation requires positive finite conductance on every live edge")
        if not ((boundary == 0) | (boundary == 1)).all():
            raise ValueError("Physical boundary must be a Boolean indicator")
        degree = incidence.abs().transpose(-1, -2).bmm(weight[..., None]).squeeze(-1)
        degree = torch.where(degree > 0, degree, 1e-30)
        # The zero-degree rows of the Laplacian stay zero, including real isolated nodes.
        safe_weight = torch.where(topology.edge_mask, weight, 1.0)
        normalized = (incidence * safe_weight.sqrt()[..., None]) * degree.rsqrt()[:, None]
        laplacian = normalized.transpose(-1, -2).bmm(normalized)
        return cls(incidence, weight, degree, laplacian, boundary, topology.node_mask)

    def matrix(self, kappa, gamma):
        diagonal = kappa[None, :, None] + gamma[None, :, None] * self.boundary[:, None]
        diagonal = torch.where(self.node_mask[:, None], diagonal, 1.0)
        return self.laplacian[:, None] + torch.diag_embed(diagonal)

    def fields(self, kappa, gamma, source, current):
        """Solve all monopole and dipole RHSs from one factorization per scale."""
        mono, dip, _ = self._fields(kappa, gamma, source, current, transfer=False)
        return mono, dip

    def fields_with_transfer(self, kappa, gamma, source, current):
        """Reuse the same factorization for the full edge-to-edge propagation kernel."""
        return self._fields(kappa, gamma, source, current, transfer=True)

    def _fields(self, kappa, gamma, source, current, *, transfer):
        b, g, n, _ = source.shape
        degree_sqrt = self.degree.sqrt()[:, None, :, None]
        mono = source * degree_sqrt
        if current is not None:
            _, _, s, e, c = current.shape
            flux = current.permute(0, 3, 1, 2, 4).reshape(b, e, g * s * c)
            dip = self.incidence.transpose(1, 2).bmm(flux).reshape(b, n, g, s * c).transpose(1, 2)
            rhs = torch.cat((mono, dip / degree_sqrt), dim=-1)
        else:
            rhs = mono
        field_columns = rhs.size(-1)
        if transfer:
            directions = self.incidence.transpose(1, 2)[:, None] / degree_sqrt
            rhs = torch.cat((rhs, directions.expand(-1, g, -1, -1)), dim=-1)
        factor = torch.linalg.cholesky(self.matrix(kappa, gamma))
        solved = torch.cholesky_solve(rhs, factor) / degree_sqrt
        cm = source.size(-1)
        mono = kappa[None, :, None, None] * solved[..., :cm]
        dip = None if current is None else solved[..., cm:field_columns].reshape(b, g, n, s, c)
        kernel = torch.einsum("ben,bgnf->bgef", self.incidence, solved[..., field_columns:]) if transfer else None
        return mono, dip, kernel


def fault_aligned_dipole(transfer, covariance, weight, psi):
    """Exact event-paired readout after marginalizing over faults; no average signed pulse."""
    kernel = transfer * covariance[:, None] * weight[:, None, None, :]
    return kernel @ psi


class PhysPropLayer(nn.Module):
    groups, cm, cd, kappa_min = 3, 4, 4, 0.02

    def __init__(self, width, *, append_fault=False):
        super().__init__()
        self.append_fault = append_fault
        self.mono_source = nn.Linear(2 * width, self.groups * self.cm)
        self.dip_source = nn.Linear(width, self.groups * self.cd)
        self.node_update = _mlp(width + self.groups * self.cm, width, width)
        self.edge_update = _mlp(width + self.groups * (3 * self.cm + 2 * self.cd), width, width)
        self.theta_kappa = nn.Parameter(torch.tensor([math.log(math.expm1(v - self.kappa_min))
                                                     for v in (0.03, 0.25, 2.0)], dtype=torch.float64))
        self.theta_gamma = nn.Parameter(torch.tensor([math.log(math.expm1(v))
                                                     for v in (2.0, 0.8, 0.2)], dtype=torch.float64))
        if append_fault:
            old = self.edge_update[0]
            expanded = nn.Linear(old.in_features + self.groups * self.cd, width)
            with torch.no_grad():
                expanded.weight.zero_()
                expanded.weight[:, :old.in_features].copy_(old.weight)
                expanded.bias.copy_(old.bias)
            self.edge_update[0] = expanded

    def scales(self):
        return F.softplus(self.theta_kappa.double()) + self.kappa_min, F.softplus(self.theta_gamma.double())

    def forward(self, edge, node, topology, medium, unit_flow, *, monopole=False, fault_covariance=None,
                expose_fault=False, event_reader=None):
        if event_reader is not None and (fault_covariance is not None or not self.append_fault):
            raise ValueError("Event-wise computation requires the dedicated appended fault readout")
        has_fault = fault_covariance is not None or event_reader is not None
        if (expose_fault or self.append_fault) and not has_fault:
            raise ValueError("The paired readouts require a fault covariance or event reader")
        b, e, _ = edge.shape
        n, g = node.size(1), self.groups
        inc_mean = medium.incidence.abs().transpose(1, 2).bmm(
            edge.double() * medium.weight[..., None]) / medium.degree[..., None]
        source = self.mono_source(torch.cat((node, inc_mean.to(node)), -1)).tanh()
        source = source.reshape(b, n, g, self.cm).transpose(1, 2).double()
        source = torch.where(topology.node_mask[:, None, :, None], source, 0.0)
        current = None
        if not monopole:
            psi = self.dip_source(edge).tanh().reshape(b, e, g, self.cd).transpose(1, 2).double()
            current = (medium.weight[:, None, None, :, None] * unit_flow[:, None, :, :, None]
                       * psi[:, :, None])
        if not has_fault:
            mono, dip = medium.fields(*self.scales(), source, current)
        else:
            if monopole:
                raise ValueError("Fault covariance requires the dipole branch")
            mono, dip, transfer = medium.fields_with_transfer(*self.scales(), source, current)
        mono_node = mono.transpose(1, 2).reshape(b, n, g * self.cm)
        u, v = topology.edge_index.unbind(1)
        mu, mv = (mono_node.gather(1, idx[..., None].expand(-1, -1, g * self.cm)) for idx in (u, v))
        delta = mu - mv
        readout = [(mu + mv) * 0.5, delta.abs(), delta * unit_flow.mean(1)[..., None]]
        response = None
        if dip is not None:
            dp = dip.transpose(1, 2).reshape(b, n, g * unit_flow.size(1) * self.cd)
            du, dv = (dp.gather(1, idx[..., None].expand(-1, -1, dp.size(-1))) for idx in (u, v))
            jump = (du - dv).reshape(b, e, g, unit_flow.size(1), self.cd)
            if fault_covariance is not None:
                response = fault_aligned_dipole(transfer, fault_covariance, medium.weight, psi).transpose(1, 2)
            elif event_reader is not None:
                response = event_reader(transfer, medium.weight, psi, edge)
                if response.shape != (b, e, g, self.cd):
                    raise ValueError("Event reader must return the aligned edge dipole channels")
            if not has_fault or expose_fault or self.append_fault:
                aligned = (jump * unit_flow.transpose(1, 2)[:, :, None, :, None]).mean(dim=3)
            else:
                aligned = response
            magnitude = (jump.square().mean(dim=3) + 1e-12).sqrt()
            readout.extend(x.reshape(b, e, g * self.cd) for x in (aligned, magnitude))
        else:
            readout.append(edge.new_zeros(b, e, 2 * g * self.cd))
        if response is not None:
            response = response.reshape(b, e, g * self.cd)
        if self.append_fault:
            readout.append(response)
        edge = edge + self.edge_update(torch.cat((edge, *(x.to(edge) for x in readout)), -1))
        node = node + self.node_update(torch.cat((node, mono_node.to(node)), -1))
        updated = torch.where(topology.edge_mask[..., None], edge, 0.0), torch.where(
            topology.node_mask[..., None], node, 0.0)
        return (*updated, response) if expose_fault else updated


class _EdgeNodeLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.node_update = _mlp(2 * width, width, width)
        self.edge_update = _mlp(3 * width, width, width)

    def forward(self, edge, node, topology, *, pointwise=False):
        u, v = topology.edge_index.unbind(1)
        em, nm = topology.edge_mask, topology.node_mask
        w = edge.size(-1)
        if pointwise:
            hu, hv = (node.gather(1, ij[..., None].expand(-1, -1, w)) for ij in (u, v))
            hu, hv = (h + self.node_update(torch.cat((h, edge), -1)) for h in (hu, hv))
        else:
            indices = torch.cat((u, v), dim=1)
            indices3 = indices[..., None].expand(-1, -1, w)
            incident = torch.cat((edge, edge), dim=1)
            degree = edge.new_zeros(nm.shape).scatter_add(1, indices, em.repeat(1, 2).to(edge))
            mean = torch.zeros_like(node).scatter_add(1, indices3, incident) / degree.clamp_min(1)[..., None]
            node = torch.where(nm[..., None], node + self.node_update(torch.cat((node, mean), -1)), 0.0)
            hu, hv = (node.gather(1, ij[..., None].expand(-1, -1, w)) for ij in (u, v))
        pair = torch.cat((edge, (hu + hv) * 0.5, (hu - hv).abs()), -1)
        edge = torch.where(em[..., None], edge + self.edge_update(pair), 0.0)
        return edge, node


class NeuralPhysarumV2(nn.Module):
    def __init__(self, rung, *, width=32, max_action=3.0, detach_physics_obs=False,
                 observation_encoding="legacy", pointwise_gru=False, pressure="legacy",
                 emergency_offset=10.0, hydraulic_fault_ratio=None, backbone="gnn", physprop_mode="full",
                 physprop_signal="nominal", fault_readout="replace"):
        super().__init__()
        if rung not in (1, 2, 3) or not isinstance(width, int) or width < 1:
            raise ValueError("Expected neural rung 1, 2 or 3 and a positive width")
        if not math.isfinite(max_action) or max_action <= 0:
            raise ValueError("Action bound must be positive and finite")
        if observation_encoding not in OBSERVATION_ENCODINGS:
            raise ValueError(f"Unknown observation encoding: {observation_encoding}")
        if pointwise_gru and rung != 3:
            raise ValueError("The pointwise GRU control requires rung 3")
        if pressure not in ("legacy", "zero", "tangent") or (rung != 3 and pressure != "legacy"):
            raise ValueError("Invalid pressure observation mode for this rung")
        if not math.isfinite(emergency_offset) or emergency_offset < 0:
            raise ValueError("Emergency pressure offset must be finite and nonnegative")
        if hydraulic_fault_ratio is not None and (pressure != "tangent" or not 0 < hydraulic_fault_ratio < 1):
            raise ValueError("Exact hydraulic fault observations require pressure channels and a valid fault ratio")
        if backbone not in BACKBONES or physprop_mode not in PHYSPROP_MODES:
            raise ValueError("Unknown neural backbone or PhysProp mode")
        if backbone == "physprop" and (rung != 3 or pointwise_gru or hydraulic_fault_ratio is not None):
            raise ValueError("PhysProp requires rung 3, shared GRU and the existing tangent sensor path")
        if backbone == "gnn" and physprop_mode != "full":
            raise ValueError("PhysProp modes require the PhysProp backbone")
        if physprop_signal not in PHYSPROP_SIGNALS:
            raise ValueError("Unknown PhysProp signal")
        if physprop_signal == "fault_delta" and (backbone != "physprop" or physprop_mode == "monopole"
                                                 or observation_encoding != "bounded"):
            raise ValueError("fault_delta requires the PhysProp dipole branch and bounded observations")
        if fault_readout not in FAULT_READOUTS:
            raise ValueError("Unknown fault_readout")
        if fault_readout != "replace" and (backbone != "physprop" or physprop_signal != "fault_delta"
                                           or physprop_mode != "full"):
            raise ValueError("A paired fault_readout requires full PhysProp with fault_delta")
        self.backbone, self.physprop_mode = backbone, physprop_mode
        self.physprop_signal = physprop_signal
        self.fault_readout = fault_readout
        self.rung = rung
        self.uses_perturbation = rung >= 2
        self.max_action = max_action
        self.detach_physics_obs = detach_physics_obs
        self.observation_encoding = observation_encoding
        self.pointwise_gru = pointwise_gru
        self.pressure, self.emergency_offset = pressure, emergency_offset
        self.hydraulic_fault_ratio = hydraulic_fault_ratio
        dim = STATE_DIM + (PERTURB_DIM if self.uses_perturbation else 0)
        self.edge_encoder = _mlp(dim, width, width)
        if rung == 3:
            self.node_encoder = _mlp(NODE_DIM + (PRESSURE_DIM if pressure != "legacy" else 0), width, width)
            self.layers = nn.ModuleList(_EdgeNodeLayer(width) for _ in range(2))
            self.memory = nn.GRUCell(width, width)
        self.readout = nn.Linear(width, 1)
        nn.init.normal_(self.readout.weight, std=1e-3)
        nn.init.zeros_(self.readout.bias)
        if backbone == "physprop":
            # Replace after common initialization so the paired encoders, GRU and head start identically.
            self.layers = nn.ModuleList((PhysPropLayer(width),
                                         PhysPropLayer(width, append_fault=fault_readout == "concat")))
        self.fault_action_gain = None
        if fault_readout == "action":
            self.fault_action_gain = nn.Linear(width, PhysPropLayer.groups * PhysPropLayer.cd, bias=False)
            nn.init.zeros_(self.fault_action_gain.weight)

    def base_policy_state_dict(self):
        """Common initialized tensors with only the new readout block removed."""
        state = self.state_dict()
        if self.fault_readout == "concat":
            key = "layers.1.edge_update.0.weight"
            n = PhysPropLayer.groups * PhysPropLayer.cd
            state[key] = state[key][:, :-n]
        elif self.fault_readout == "action":
            state.pop("fault_action_gain.weight")
        return state

    def propagation_scales(self):
        if self.backbone != "physprop":
            return None
        with torch.no_grad():
            return [{"kappa": k.tolist(), "gamma": g.tolist()} for k, g in
                    (layer.scales() for layer in self.layers)]

    def forward(self, observations, topology, hidden, chart, shares, initial, *, event_reader=None):
        if event_reader is not None and (self.fault_readout != "concat" or self.detach_physics_obs
                                        or observations.fault_events is None
                                        or observations.fault_covariance is not None):
            raise ValueError("Edge event attention requires unpooled observations and the concat readout")
        edge, node = observations.edge, observations.node
        fault_response = None
        if self.detach_physics_obs:
            edge = torch.cat((edge[..., :2], edge[..., 2:].detach()), dim=-1)
            node = node.detach()
        edge = self.edge_encoder(edge.to(self.readout.weight))
        em = topology.edge_mask[..., None]
        edge = torch.where(em, edge, 0.0)
        if self.rung == 3:
            node = self.node_encoder(node.to(edge))
            node = torch.where(topology.node_mask[..., None], node, 0.0)
            if self.backbone == "physprop":
                w, q, boundary = observations.conductance, observations.unit_flow, observations.boundary
                if w is None or q is None or boundary is None:
                    raise ValueError("PhysProp requires conductance, oriented flow and boundary observations")
                if self.detach_physics_obs:
                    w, q = w.detach(), q.detach()
                q = torch.where(topology.edge_mask[:, None], q, 0.0)
                medium = PropagationMedium.construct(topology, w, boundary)
                covariance = None
                if self.physprop_signal == "fault_delta" and event_reader is None:
                    covariance = observations.fault_covariance
                    if covariance is None or covariance.shape != (edge.size(0), edge.size(1), edge.size(1)):
                        raise ValueError("PhysProp fault_delta requires a matching fault covariance")
                    live = topology.edge_mask
                    covariance = torch.where(live[..., None] & live[:, None], covariance, 0.0)
                    if self.detach_physics_obs:
                        covariance = covariance.detach()
                if self.fault_readout == "replace":
                    for layer in self.layers:
                        edge, node = layer(edge, node, topology, medium, q, monopole=self.physprop_mode == "monopole",
                                           fault_covariance=covariance)
                else:
                    edge, node = self.layers[0](edge, node, topology, medium, q)
                    edge, node, fault_response = self.layers[1](
                        edge, node, topology, medium, q, fault_covariance=covariance, expose_fault=True,
                        event_reader=event_reader)
            else:
                for layer in self.layers:
                    edge, node = layer(edge, node, topology, pointwise=self.pointwise_gru)
            h = torch.zeros_like(edge) if hidden is None else hidden
            hidden = self.memory(edge.flatten(0, 1), h.flatten(0, 1)).reshape_as(edge)
            hidden = torch.where(em, hidden, 0.0)
            edge = hidden
        logit = self.readout(edge).squeeze(-1)
        if self.fault_action_gain is not None:
            gain = self.fault_action_gain(edge).tanh()
            logit = logit + (gain * fault_response.to(gain)).sum(-1) / math.sqrt(gain.size(-1))
        action = self.max_action * logit.tanh()
        return torch.where(topology.edge_mask, action.double(), 0.0), hidden


class ClassicalPhysarum(nn.Module):
    """Frozen-stimulus integration of the growth/decay law in native coordinates."""

    def __init__(self, alpha, mu, *, perturb):
        super().__init__()
        if not all(math.isfinite(p) and p > 0 for p in (alpha, mu)):
            raise ValueError("Classical growth exponent and decay must be positive and finite")
        self.alpha, self.mu = alpha, mu
        self.uses_perturbation = perturb
        self.observation_encoding = "legacy"

    def forward(self, observations, topology, hidden, chart, shares, initial):
        mask = topology.edge_mask
        flow = observations.nominal_rms
        if self.uses_perturbation:
            flow = (0.5 * (flow.square() + observations.perturbed_rms.square())).sqrt()
        mean = flow.sum(-1, keepdim=True) / mask.sum(-1, keepdim=True)
        stimulus = torch.where(mask, flow / mean.clamp_min(1e-30), 1.0).pow(self.alpha)
        d, d_ref = chart.to_native(shares), chart.to_native(initial)
        proposed = math.exp(-self.mu) * d - math.expm1(-self.mu) * d_ref * stimulus
        ratio = torch.where(mask, proposed, 1.0) / torch.where(mask, d, 1.0)
        return chart.exponent * ratio.log(), None


@dataclass(frozen=True)
class AdaptationTrajectory:
    shares: tuple[torch.Tensor, ...]
    actions: tuple[torch.Tensor, ...]


def rollout(policy, chart, batch, *, steps=15, topology=None, initial=None, perturb_at_step=None):
    """Apply one physics observation and one policy action per adaptation step."""
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("Expected a positive integer number of adaptation steps")
    if not torch.equal(chart.edge_mask, batch.edge_mask):
        raise ValueError("Material chart and physics must use the same valid edges")
    topology = prepare_topology(batch) if topology is None else topology
    if isinstance(batch, WaterNetworkBatch):
        batch = hydraulic_batch(batch, topology)
    x0 = uniform_native_shares(chart) if initial is None else initial
    chart.require_feasible(x0, atol=1e-12)
    x, hidden = x0, None
    medium = getattr(policy, "backbone", "gnn") == "physprop"
    freeze_medium = medium and policy.physprop_mode == "frozen_medium"
    fault_alignment = medium and policy.physprop_signal == "fault_delta"
    fault_events = getattr(policy, "requires_fault_events", False)
    w0 = None
    states, actions = [x], []
    for step in range(steps):
        if perturb_at_step is not None:
            x = perturb_at_step(step, x)
            if freeze_medium and step == 0 and not torch.equal(x, x0):
                raise ValueError("The frozen medium must originate at the supplied initial design")
        fields = observe(x, chart, batch, topology, perturb=policy.uses_perturbation,
                         encoding=policy.observation_encoding, pressure=getattr(policy, "pressure", "legacy"),
                         emergency_offset=getattr(policy, "emergency_offset", 10.0),
                         hydraulic_fault_ratio=getattr(policy, "hydraulic_fault_ratio", None),
                         propagation_medium=medium, fault_alignment=fault_alignment, fault_events=fault_events,
                         track_nominal_power=getattr(policy, "tracks_nominal_power", False),
                         keep_hydraulic_pair=getattr(policy, "reads_load_probe", False))
        if freeze_medium:
            if w0 is None:
                w0 = fields.conductance.detach()
            fields = replace(fields, conductance=w0)
        action, hidden = policy(fields, topology, hidden, chart, x, x0)
        logits = torch.where(topology.edge_mask, x, 1.0).log() + action
        x = box_softmax(logits, chart)
        states.append(x)
        actions.append(action)
    return AdaptationTrajectory(tuple(states), tuple(actions))

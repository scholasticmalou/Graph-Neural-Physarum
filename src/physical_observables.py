"""Physical state and frozen-tangent perturbation observations for Neural Physarum."""

from dataclasses import dataclass, replace

import networkx as nx
import torch
from torch.nn import functional as F

from .datasets import GraphBatch
from .fault_event_gate import FaultEvents
from .hanoi_hydraulics import (
    WATER_GAMMA_KW, WaterNetworkBatch, _compute_resistance_coeff, _headloss_and_deriv_q, solve_hazen_williams,
)
from .physics import InfeasibleFlowError, build_grounded_laplacian


STATE_DIM = 5
PERTURB_DIM = 5
NODE_DIM = 4
PRESSURE_DIM = 2
RESPONSE_DIM = 3 + STATE_DIM + 2
OBSERVATION_ENCODINGS = ("legacy", "bounded")


@dataclass(frozen=True)
class PreparedTopology:
    edge_index: torch.Tensor
    edge_mask: torch.Tensor
    node_mask: torch.Tensor
    fixed: torch.Tensor
    admissible_closure: torch.Tensor

    @property
    def free(self):
        return self.node_mask & ~self.fixed

    def incidence(self, dtype):
        return self.full_incidence(dtype) * self.free.unsqueeze(1)

    def full_incidence(self, dtype):
        a, b = self.edge_index.unbind(dim=1)
        n = self.node_mask.size(-1)
        incidence = F.one_hot(a, n).to(dtype) - F.one_hot(b, n).to(dtype)
        return incidence * self.edge_mask.unsqueeze(-1) * self.node_mask.unsqueeze(1)


def prepare_topology(batch: GraphBatch | WaterNetworkBatch) -> PreparedTopology:
    """Validate topology and choose gauges once, outside the rollout."""
    em, nm = batch.edge_mask, batch.node_mask
    edges = torch.where(em[:, None], batch.edge_index, 0)
    water = isinstance(batch, WaterNetworkBatch)
    fixed = batch.effective_res_mask() if water else torch.zeros_like(nm)
    eligible = torch.zeros_like(em)
    edges_cpu, em_cpu, nm_cpu = (x.cpu() for x in (edges, em, nm))
    references = fixed.cpu().clone()
    demands = batch.demands.cpu().double()
    for i in range(em.shape[0]):
        nodes = nm_cpu[i].nonzero().flatten().tolist()
        edge_ids = em_cpu[i].nonzero().flatten().tolist()
        if not nodes or not edge_ids:
            raise ValueError("Physical topology must contain valid nodes and edges")
        pairs = edges_cpu[i, :, edge_ids].T.tolist()
        node_set = set(nodes)
        if any(a == b or a not in node_set or b not in node_set for a, b in pairs):
            raise ValueError("Valid edges must join distinct live nodes")
        values = demands[i, :, nodes] if water else demands[i, nodes]
        if not torch.isfinite(values).all():
            raise ValueError("Valid demands must be finite")
        graph = nx.MultiGraph()
        graph.add_nodes_from(nodes)
        graph.add_edges_from(pairs)
        for component in nx.connected_components(graph):
            members = sorted(component)
            if water:
                if not references[i, members].any():
                    raise InfeasibleFlowError("Hydraulic component has no fixed-head boundary")
            else:
                injection = demands[i, members]
                tol = max(1e-12, 8 * torch.finfo(batch.demands.dtype).eps)
                if (injection.sum(0).abs() > tol * injection.abs().amax(0)).any():
                    raise InfeasibleFlowError("Linear component has unbalanced injection")
                references[i, members[0]] = True
        if water:
            anchor = nm_cpu.shape[1]
            graph.add_edges_from((anchor, n) for n in nodes if references[i, n])
        bridges = {tuple(sorted(pair)) for pair in nx.bridges(graph)}
        eligible[i, edge_ids] = torch.tensor(
            [tuple(sorted(pair)) not in bridges for pair in pairs], device=em.device,
        )
    return PreparedTopology(edges, em, nm, references.to(nm.device), eligible)


def _tangent_system(weights, topology):
    b, k, m = weights.shape
    n = topology.node_mask.size(-1)

    def repeat(x):
        return x[:, None].expand(b, k, *x.shape[1:]).flatten(0, 1)

    return build_grounded_laplacian(
        weights.reshape(b * k, m), torch.ones_like(weights).reshape(b * k, m),
        repeat(topology.edge_index), n, repeat(topology.node_mask),
        repeat(topology.edge_mask), ground_mask=repeat(topology.fixed),
    ).reshape(b, k, n, n)


@dataclass(frozen=True)
class LinearState:
    flow: torch.Tensor
    drop: torch.Tensor
    potential: torch.Tensor
    weight: torch.Tensor
    inverse: torch.Tensor | None


def linear_state(native, batch, topology, *, transfer):
    """Grounded Kirchhoff solve, optionally including inverse RHS in one solve."""
    w = native / torch.where(topology.edge_mask, batch.lengths.double(), 1.0)
    w = torch.where(topology.edge_mask, w, 0.0)
    demand = torch.where(topology.node_mask[..., None], batch.demands.double(), 0.0)
    rhs = demand * topology.free[..., None]
    k, n = demand.size(-1), demand.size(1)
    if transfer:
        eye = torch.eye(n, dtype=w.dtype, device=w.device)
        rhs = torch.cat((rhs, eye * topology.free[..., None]), dim=-1)
    sol = torch.linalg.solve(_tangent_system(w[:, None], topology)[:, 0], rhs)
    potential = sol[..., :k]
    u, v = topology.edge_index.unbind(dim=1)
    uu, vv = (ij[..., None].expand(-1, -1, k) for ij in (u, v))
    drop = (potential.gather(1, uu) - potential.gather(1, vv)).transpose(1, 2)
    drop = torch.where(topology.edge_mask[:, None], drop, 0.0)
    flow = drop * w[:, None]
    net = torch.zeros_like(demand).scatter_add(1, uu, flow.transpose(1, 2))
    net = net.scatter_add(1, vv, -flow.transpose(1, 2))
    tol = 1e-7 * demand.abs().amax(dim=1)
    if not torch.isfinite(sol).all() or ((net - demand).abs().amax(dim=1) > tol).any():
        raise FloatingPointError("Invalid Kirchhoff state or conservation residual")
    return LinearState(flow, drop, potential, w, sol[..., k:] if transfer else None)


def transfer_impedance(weights, topology, inverse=None, *, return_node_transfer=False):
    """Compute edge transfer on the free-potential subspace."""
    if inverse is not None:
        if return_node_transfer:
            raise ValueError("Node transfer requires the grounded tangent solve")
        u, v = topology.edge_index.unbind(dim=1)
        batch = torch.arange(u.size(0), device=u.device)[:, None, None]
        c = (inverse[batch, u[:, :, None], u[:, None, :]]
             - inverse[batch, u[:, :, None], v[:, None, :]]
             - inverse[batch, v[:, :, None], u[:, None, :]]
             + inverse[batch, v[:, :, None], v[:, None, :]])[:, None]
        c = c * (topology.edge_mask[:, None, :, None] & topology.edge_mask[:, None, None, :])
    else:
        a = topology.incidence(weights.dtype)[:, None]
        system = _tangent_system(weights, topology)
        scale = system.diagonal(dim1=-2, dim2=-1).sqrt()
        # Diagonal congruence scaling preserves the free-node solution.
        normalized = system / scale[..., :, None] / scale[..., None, :]
        rhs = a.transpose(-1, -2) / scale[..., :, None]
        solved = torch.linalg.solve(normalized, rhs)
        c = (a / scale[..., None, :]) @ solved
        if return_node_transfer:
            return c, solved / scale[..., :, None]
    return c


def _closure_gain(weights, transfer, topology):
    leverage = (weights * transfer.diagonal(dim1=-2, dim2=-1)).clamp(0.0, 1.0)
    denom = 1.0 - leverage
    t = ((denom - 1e-6) / (1e-4 - 1e-6)).clamp(0.0, 1.0)
    taper = t.square() * (3.0 - 2.0 * t)
    inverse = taper / denom.clamp_min(1e-6)
    inverse = torch.where(topology.admissible_closure[:, None], inverse, 0.0)
    return inverse, leverage


def closure_response(flow, weights, transfer, topology):
    """Return each frozen-tangent closure and the pair mask, in [B,K,E,F] order."""
    inverse, leverage = _closure_gain(weights, transfer, topology)
    perturbation = weights[..., :, None] * transfer * (flow * inverse)[..., None, :]
    m = flow.size(-1)
    off_diag = ~torch.eye(m, dtype=torch.bool, device=flow.device)
    pairs = (topology.edge_mask[:, :, None] & topology.admissible_closure[:, None, :]) & off_diag
    return flow[..., None] + perturbation, pairs, leverage


def _pressure_margins(head, threshold, scale, node_transfer, flow, gain, topology):
    delta = node_transfer * (flow * gain)[..., None, :]
    margin = (head[..., None] - threshold[:, None, :, None] + delta) / scale[:, None, :, None]
    valid = topology.admissible_closure[:, None, None, :] & topology.free[:, None, :, None]
    return margin, valid.expand_as(margin)


def _pressure_observations(margin, valid):
    worst = margin.masked_fill(~valid, torch.inf).amin(dim=(1, 3))
    worst = torch.where(valid.any(dim=(1, 3)), worst, 0.0)
    shortfall = F.softplus(-margin)
    bounded = torch.stack((worst / torch.hypot(worst, torch.ones_like(worst)),
                           torch.where(valid, shortfall / (1 + shortfall), 0.0).sum(dim=(1, 3))
                           / valid.sum(dim=(1, 3)).clamp_min(1)), dim=-1)
    return bounded


def _nonlinear_fault_states(native, batch, topology, ratio):
    """Return differentiable H, Q and dH with the last axis indexing faults."""
    eligible = batch.non_bridge_mask & topology.edge_mask
    if not torch.equal(eligible, topology.admissible_closure):
        raise ValueError("Observation and hydraulic scoring fault masks differ")
    graph, fault = eligible.nonzero(as_tuple=True)
    b, m = native.shape
    k, n = batch.num_scenarios, batch.num_nodes
    values = (native.new_zeros((b, m, k, n)), native.new_zeros((b, m, k, m)))
    if graph.numel() == 0:
        head, pipe = (value.movedim(1, -1) for value in values)
        return head, pipe, pipe
    faults = batch.slice(graph)
    shrink = torch.arange(m, device=native.device) == fault[:, None]
    diameter = native[graph]
    diameter = torch.where(shrink, diameter * ratio, diameter)
    state = solve_hazen_williams(diameter, faults, call_tag="n1")
    return tuple(
        out.index_put((graph, fault), state[name]).movedim(1, -1)
        for name, out in zip(("H", "Q", "dH"), (values[0], values[1], values[1]))
    )


def _relative_log(value, mask):
    value = torch.where(mask, value, 0.0)
    mean = value.sum(-1, keepdim=True) / mask.sum(-1, keepdim=True).clamp_min(1)
    floor = (mean * 1e-8).clamp_min(1e-30)
    return torch.where(mask, (value + floor).log() - (mean + floor).log(), 0.0)


def _contrast(value, reference):
    return (value - reference) / (value + reference)


def _relative_contrast(value, mask):
    value = torch.where(mask, value, 0.0)
    mean = value.sum(-1, keepdim=True) / mask.sum(-1, keepdim=True).clamp_min(1)
    floor = (mean * 1e-4).clamp_min(1e-30)
    return torch.where(mask, (value - mean) / (value + mean + 2 * floor), 0.0)


@dataclass(frozen=True)
class ResponseEvents:
    values: torch.Tensor
    valid: torch.Tensor
    weight: torch.Tensor


@dataclass(frozen=True)
class Observations:
    edge: torch.Tensor
    node: torch.Tensor
    nominal_rms: torch.Tensor
    perturbed_rms: torch.Tensor | None
    events: ResponseEvents | None = None
    conductance: torch.Tensor | None = None
    unit_flow: torch.Tensor | None = None
    boundary: torch.Tensor | None = None
    fault_covariance: torch.Tensor | None = None
    fault_events: FaultEvents | None = None
    nominal_power: torch.Tensor | None = None
    hydraulic_pair: tuple[torch.Tensor, torch.Tensor] | None = None
    service_margin: torch.Tensor | None = None
    service_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None


def normalized_oriented_flow(flow, rms, edge_mask):
    return torch.where(edge_mask[:, None], flow / torch.hypot(flow, rms[:, None]), 0.0)


def _signed_fault_response(flow, fault, pair, edge_mask, q_floor):
    flow = torch.where(edge_mask[:, None], flow.double(), 0.0)
    scale = (flow.square().sum(-1) / edge_mask.sum(-1, keepdim=True) + q_floor.square()).sqrt()
    delta = torch.where(pair[:, None], fault.double() - flow[..., None], 0.0)
    aligned = delta / torch.hypot(delta, scale[..., None, None])
    return aligned.transpose(1, 2).flatten(2)


def fault_response_covariance(flow, fault, pair, admissible, edge_mask, q_floor):
    """Uncentered Gram of same-event signed rerouting, with inactive edge rows zeroed."""
    events = _signed_fault_response(flow, fault, pair, edge_mask, q_floor)
    count = flow.size(1) * admissible.sum(-1).clamp_min(1)
    return events.bmm(events.transpose(1, 2)) / count[:, None, None]


def _fault_events(flow, fault, pair, topology, q_floor, pressure_fields):
    margin, node_valid = pressure_fields
    shortfall = F.softplus(-torch.where(node_valid, margin, 0.))
    severity = torch.where(node_valid, shortfall / (1 + shortfall), 0.).sum(2)
    severity = severity / node_valid.sum(2).clamp_min(1)
    z = _signed_fault_response(flow, fault, pair, topology.edge_mask, q_floor)
    rms = torch.linalg.vector_norm(z, dim=1) / topology.edge_mask.sum(-1, keepdim=True).to(z).sqrt()
    valid = topology.admissible_closure[:, None].expand_as(severity)
    return FaultEvents(z, severity.flatten(1), rms, valid.flatten(1))


def _response_events(flow, fault, diss, shares, density, edge, pair, topology, q_floor,
                     event_service):
    """Keep the closure axis and use common per-graph scales for response magnitudes."""
    em = topology.edge_mask
    count = em.sum(-1, keepdim=True)
    flow_scale = flow.abs().mean(1).sum(-1, keepdim=True) / count + q_floor
    density_scale = (density * em).sum(-1, keepdim=True) / count
    magnitudes = (
        fault.abs().mean(1) / flow_scale[..., None],
        (fault - flow[..., None]).abs().mean(1) / flow_scale[..., None],
        diss.mean(1) / shares[..., None] / density_scale.clamp_min(1e-30)[..., None],
    )
    response = torch.stack([v / (1 + v) for v in magnitudes], -1)
    event = torch.cat((edge, event_service), -1)
    payload = torch.cat((response, event[:, None].expand(-1, edge.size(1), -1, -1)), -1)
    weight = topology.admissible_closure.to(edge.dtype)
    weight = weight / weight.sum(-1, keepdim=True).clamp_min(1)
    return ResponseEvents(torch.where(pair[..., None], payload, 0.0), pair, weight)


def hydraulic_batch(batch, topology):
    """Replace ignored coordinates before passing them to the hydraulic backend."""
    nm, em = topology.node_mask, topology.edge_mask
    elevations = None if batch.elevations is None else torch.where(nm, batch.elevations, 0.0)
    return replace(
        batch, edge_index=topology.edge_index,
        lengths=torch.where(em, batch.lengths, 1.0),
        roughness=torch.where(em, batch.roughness, 130.0),
        demands=torch.where(nm[:, None], batch.demands, 0.0),
        elevations=elevations, res_mask=topology.fixed,
        h_min_node=torch.where(nm, batch.effective_h_min(), 0.0),
    )


def observe(shares, chart, batch, topology, *, perturb, encoding="legacy", pressure="legacy",
            emergency_offset=10.0, response_events=False, hydraulic_fault_ratio=None,
            propagation_medium=False, fault_alignment=False, fault_events=False, track_nominal_power=False,
            keep_hydraulic_pair=False, hydraulic_sink=None):
    """Evaluate the present physical design and form dimensionless graph fields."""
    if encoding not in OBSERVATION_ENCODINGS:
        raise ValueError(f"Unknown observation encoding: {encoding}")
    if pressure not in ("legacy", "zero", "tangent") or (pressure == "tangent" and not perturb):
        raise ValueError("Invalid pressure observation mode for this perturbation setting")
    if response_events and (not perturb or encoding != "bounded"):
        raise ValueError("Response events require bounded perturbation observations")
    bounded = encoding == "bounded"
    relative = _relative_contrast if bounded else _relative_log
    native = chart.to_native(shares)
    em, nm = topology.edge_mask, topology.node_mask
    water = isinstance(batch, WaterNetworkBatch)
    if keep_hydraulic_pair and not water:
        raise ValueError("Hazen-Williams observations require a hydraulic batch")
    if fault_alignment and (not perturb or not propagation_medium or not bounded
                            or hydraulic_fault_ratio is not None or (water and pressure != "tangent")):
        raise ValueError("Fault covariance requires bounded perturbations and the tangent propagation medium")
    if fault_events and (not fault_alignment or not water):
        raise ValueError("Fault event weighting requires the aligned tangent water observations")
    if hydraulic_fault_ratio is not None and (
        not water or not perturb or pressure != "tangent" or response_events
        or not 0 < hydraulic_fault_ratio < 1
    ):
        raise ValueError("Exact fault observations require water, pressure channels and a valid fault ratio")
    if water:
        sol = solve_hazen_williams(native, batch)
        if hydraulic_sink is not None:
            hydraulic_sink(sol)
        flow, drop = sol["Q"], sol["dH"]
        demand = batch.demands.double()
        head_threshold = batch.effective_h_min(torch.float64)
        supply = batch.effective_res_heads(torch.float64)
        hi = supply.masked_fill(~topology.fixed, -torch.inf).amax(-1, keepdim=True)
        lo = head_threshold.masked_fill(~topology.free, torch.inf).amin(-1, keepdim=True)
        head_scale = torch.where(topology.free.any(-1, keepdim=True), (hi - lo).abs(), 1.0).clamp_min(1e-6)
        scenario_margin = (sol["H"] - head_threshold[:, None]) / head_scale[:, None]
        margin = torch.where(topology.free[:, None], scenario_margin, 0.0).amin(1)
        nominal_margin = margin
        severity = F.softplus(-margin)
        if bounded:
            service = torch.stack((margin / torch.hypot(margin, torch.ones_like(margin)),
                                   severity / (1 + severity)), dim=-1)
        else:
            service = torch.stack((margin.asinh(), severity), dim=-1)
        service = torch.where(topology.free[..., None], service, 0.0)
        boundary = topology.fixed.to(shares.dtype)
        weights = None
        if perturb:
            resistance = _compute_resistance_coeff(native, batch.lengths, batch.roughness, em)
            q_scale = (demand.abs() * topology.free[:, None]).sum(-1, keepdim=True)
            _, _, weights = _headloss_and_deriv_q(
                flow, resistance, em, eps_q=(1e-3 * q_scale).clamp_min(1e-14),
            )
            if pressure == "tangent" or response_events:
                c, z = transfer_impedance(weights, topology, return_node_transfer=True)
            else:
                c = transfer_impedance(weights, topology)
    else:
        sol = linear_state(native, batch, topology, transfer=perturb)
        flow, drop = sol.flow, sol.drop
        demand = torch.where(nm[:, None], batch.demands.transpose(1, 2).double(), 0.0)
        service = shares.new_zeros((*nm.shape, 2))
        boundary = shares.new_zeros(nm.shape)
        weights = sol.weight[:, None]
        if perturb:
            c = transfer_impedance(weights, topology, sol.inverse)

    q_floor = (1e-8 * demand.abs().sum(-1).amax(-1, keepdim=True)).clamp_min(1e-30)
    q_rms = (flow.square().mean(1) + q_floor.square()).sqrt()
    dp_mean = drop.abs().mean(1).sum(-1, keepdim=True) / em.sum(-1, keepdim=True)
    dp_floor = (1e-8 * dp_mean).clamp_min(1e-30)
    dp_rms = (drop.square().mean(1) + dp_floor.square()).sqrt()
    x = torch.where(em, shares, 1.0)
    size = em.sum(-1, keepdim=True).to(x.dtype)
    x_relative = _contrast(x * size, 1.) if bounded else x.log() + size.log()
    position = (shares - chart.lower) / (chart.upper - chart.lower).clamp_min(1e-15)
    density = (flow * drop).abs().mean(1) / x
    edge_features = [
        x_relative, position, relative(q_rms, em), relative(dp_rms, em), relative(density, em),
    ]
    events = None
    pressure_fields = None
    fault_rms = None
    covariance = events_for_gate = None
    if perturb:
        fault, pair, leverage = closure_response(flow, weights, c, topology)
        if fault_alignment and not fault_events:
            covariance = fault_response_covariance(flow, fault, pair, topology.admissible_closure, em, q_floor)
        if hydraulic_fault_ratio is not None:
            fault_head, fault, fault_drop = _nonlinear_fault_states(
                native, batch, topology, hydraulic_fault_ratio,
            )
        count = pair.sum(-1).clamp_min(1)
        fault_sq = torch.where(pair[:, None], fault.square(), 0.0).mean(1).sum(-1) / count
        fault_rms = torch.where(pair.any(-1), (fault_sq + q_floor.square()).sqrt(), q_rms)
        peak = torch.where(pair[:, None], fault.abs(), 0.0).amax((1, 3))
        peak = torch.where(pair.any(-1), (peak.square() + q_floor.square()).sqrt(), q_rms)
        safe_weight = torch.where(em[:, None], weights, 1.0)
        diss = torch.where(pair[:, None], fault.square() / safe_weight[..., None], 0.0)
        if hydraulic_fault_ratio is not None:
            diss = torch.where(pair[:, None], (fault * fault_drop).abs(), 0.0)
        fault_density = diss.mean(1).sum(-1) / (x * count)
        ell = leverage.mean(1)
        if bounded:
            disruption = (_contrast(1 - ell, 1.), _contrast(fault_rms, q_rms), _contrast(peak, q_rms))
        else:
            disruption = ((1 - ell).clamp_min(1e-4).log(), (fault_rms / q_rms).log(),
                          (peak / q_rms).log())
        edge_features.extend((ell, *disruption, relative(fault_density, em)))
        if water and (pressure == "tangent" or response_events):
            elevation = torch.zeros_like(head_threshold) if batch.elevations is None else batch.elevations.double()
            threshold = torch.maximum(head_threshold - emergency_offset, elevation)
            if hydraulic_fault_ratio is None:
                gain, _ = _closure_gain(weights, c, topology)
                pressure_fields = _pressure_margins(sol["H"], threshold, head_scale, z, flow, gain, topology)
            else:
                margin = (fault_head - threshold[:, None, :, None]) / head_scale[:, None, :, None]
                valid = topology.admissible_closure[:, None, None, :] & topology.free[:, None, :, None]
                pressure_fields = margin, valid.expand_as(margin)
        if fault_events:
            events_for_gate = _fault_events(flow, fault, pair, topology, q_floor, pressure_fields)
        if response_events:
            event_service = shares.new_zeros((*em.shape, 2))
            if pressure_fields is not None:
                event_margin, valid = pressure_fields
                worst = event_margin.masked_fill(~valid, torch.inf).amin(dim=(1, 2))
                present = valid.any(dim=(1, 2))
                worst = torch.where(present, worst, 0.0)
                event_service = torch.stack((worst / torch.hypot(worst, torch.ones_like(worst)), present), -1)
            base = torch.stack(edge_features[:STATE_DIM], -1)
            events = _response_events(flow, fault, diss, x, density, base, pair, topology, q_floor, event_service)
    edge = torch.stack(edge_features, dim=-1)
    node_demand = relative(demand.abs().mean(1), nm)
    node = torch.cat((service, node_demand[..., None], boundary[..., None]), dim=-1)
    if pressure != "legacy":
        extra = shares.new_zeros((*nm.shape, PRESSURE_DIM))
        if water and pressure == "tangent":
            extra = _pressure_observations(*pressure_fields)
        node = torch.cat((node, extra), dim=-1)
    if propagation_medium and weights is None:
        raise ValueError("Propagation medium requires the physical tangent conductance")
    power = None
    if track_nominal_power:
        power = (flow * drop).masked_fill(~em[:, None], 0.).sum(-1).mean(-1)
        power = power * WATER_GAMMA_KW if water else power
    return Observations(torch.where(em[..., None], edge, 0.0), torch.where(nm[..., None], node, 0.0),
                        torch.where(em, q_rms, 0.0), None if fault_rms is None else torch.where(em, fault_rms, 0.0),
                        events, conductance=torch.where(em, weights.mean(1), 0.0) if propagation_medium else None,
                        unit_flow=normalized_oriented_flow(flow, q_rms, em) if propagation_medium else None,
                        boundary=torch.where(nm, boundary, 0.0) if propagation_medium else None,
                        fault_covariance=covariance, fault_events=events_for_gate, nominal_power=power,
                        hydraulic_pair=(flow.detach(), drop.detach()) if keep_hydraulic_pair else None,
                        service_margin=nominal_margin if water else None,
                        service_state=(sol['H'], flow, scenario_margin) if keep_hydraulic_pair else None)

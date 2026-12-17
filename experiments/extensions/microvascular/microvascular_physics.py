"""Tier-1 Biological Microvascular Perfusion & Thrombosis Self-Healing Physics Adapter.

Implements the confirmed GenFP Phase-3 cross-physics extension domain without modifying
any existing `src/` module, while staying 100% plug-compatible with `MaterialCoordinates`,
`box_softmax`, and `prepare_topology`.

Physical equations (exact match to Secomb NetFlowV2 `viscor.cpp` & `RheolParams.dat`):
- Material coordinate: lumen volume x_e = (pi/4) * L_e * D_e^2 / B  (exponent = 2.0, coeff = pi/4).
- Non-Newtonian apparent viscosity (Pries et al. 1994 Circ. Res. + Pries & Secomb 2005 ESL):
    d_corr = D * (92 / MCV)^(1/3)
    C(d)   = (0.8 + exp(-0.075 d)) * (-1 + 1/(1 + 1e-11 d^12)) + 1/(1 + 1e-11 d^12)
    eta45  = 6.0 * exp(-0.085 d) + 3.2 - 2.44 * exp(-0.06 d^0.645)
    hdfac  = ((1 - H_D)^C - 1) / ((1 - 0.45)^C - 1)
    f_esl  = (d / (d - W_opt))^2
    eta_vivo = v_plas * (1 + (eta45 - 1) * hdfac * f_esl) * f_esl     [cP = mPa*s]
- Poiseuille conductance (in consistent micro-units: D, L in um; P in mmHg; Q in nl/min):
    1 mmHg = 133.322368 Pa, 1 cP = 1e-3 Pa*s, 1 um^3/s = 6e-5 nl/min.
    G_e = (pi * D_e^4) / (128 * mu_e * L_e) * UNIT_SCALE   [nl / (min * mmHg)]
- Linearized Tier-1 flow balance (fixed hematocrit H_D, non-Newtonian D-dependent viscosity):
    L_G(D) P = q_bc   (Dirichlet pressure BCs on `fixed_mask`, prescribed inflow/outflow `demands` on free nodes)
- Service constraint: minimum capillary perfusion |Q_e| >= Q_e^min on `capillary_mask`.
- Online disturbance: micro-thrombosis occlusion (shrinking occluded edge diameter by `d_occlude_ratio`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
import re

import networkx as nx
import numpy as np
import torch

from src.material_coordinates import MaterialCoordinates


# Unit conversion: D [um], L [um], mu [cP = mPa*s], dP [mmHg] -> Q [nl/min]
# Q [m^3/s] = pi * (D*1e-6)^4 * (dP*133.322368) / (128 * (mu*1e-3) * (L*1e-6))
#           = (pi/128) * (D^4 * dP / (mu * L)) * 133.322368 * 1e-15 [m^3/s]
# 1 m^3/s = 1e12 nl/s = 6e13 nl/min  =>  factor = 133.322368 * 6e-2 = 7.99934208
POISEUILLE_UNIT_FACTOR = (math.pi / 128.0) * 133.322368 * 6.0e-2  # nl / (min * mmHg) * (cP / um^3)
# Shear stress tau [dyn/cm^2]: tau = (D * |dP|) / (4 * L), 1 mmHg = 1333.22368 dyn/cm^2
SHEAR_UNIT_FACTOR = 1333.22368 / 4.0
# Viscous pumping power conversion: 1 nl*mmHg/min = 1e-12 m^3 * 133.322368 Pa / 60 s = 2.2220395e-3 nW
POWER_NW_PER_NL_MMHG_MIN = 133.322368 * 1.0e-3 / 60.0

# Exact RheolParams.dat parameters from Secomb NetFlowV2 (rat mesentery in vivo)
SECOMB_VPLAS_CP = 1.0466
SECOMB_MCV = 55.0
SECOMB_MCVCORR = (92.0 / SECOMB_MCV) ** (1.0 / 3.0)
SECOMB_OPTW = 1.1
SECOMB_DEFAULT_HD = 0.40


@dataclass(frozen=True)
class MicrovascularBatch:
    """Batched microvascular network representation plug-compatible with GenFP charts & topology."""

    coords: torch.Tensor            # (B, N, 3) [um]
    edge_index: torch.Tensor        # (B, 2, E) long
    lengths: torch.Tensor           # (B, E) [um]
    node_mask: torch.Tensor         # (B, N) bool
    edge_mask: torch.Tensor         # (B, E) bool
    fixed_mask: torch.Tensor        # (B, N) bool — Dirichlet pressure nodes (arteriolar inlets / venular outlets)
    bc_pressure: torch.Tensor       # (B, N) [mmHg] — prescribed pressures on fixed_mask
    node_inflow: torch.Tensor       # (B, N) [nl/min] — prescribed external inflow (+in / -out) on free nodes
    hematocrit: torch.Tensor        # (B, E) discharge hematocrit H_D in (0, 0.7)
    capillary_mask: torch.Tensor    # (B, E) bool — tissue-perfusing capillaries with perfusion floor
    q_min_capillary: torch.Tensor   # (B, E) [nl/min] — minimum required |Q_e| on capillary_mask
    d_init: torch.Tensor            # (B, E) [um] — initial / reference anatomical diameters
    budget: torch.Tensor            # (B,) [um^3] — conserved lumen volume sum_e (pi/4) L_e D_e^2
    d_min: float = 3.5              # [um] physical RBC transit lower diameter bound (> optw / mcvcorr)
    d_max: float = 60.0             # [um] upper arteriolar/venular diameter bound
    in_vivo: bool = True            # True -> Pries-Secomb 2005 in-vivo ESL; False -> Pries 1994 in-vitro

    @property
    def batch_size(self) -> int:
        return int(self.lengths.size(0))

    def to(self, device) -> "MicrovascularBatch":
        return replace(
            self,
            coords=self.coords.to(device),
            edge_index=self.edge_index.to(device),
            lengths=self.lengths.to(device),
            node_mask=self.node_mask.to(device),
            edge_mask=self.edge_mask.to(device),
            fixed_mask=self.fixed_mask.to(device),
            bc_pressure=self.bc_pressure.to(device),
            node_inflow=self.node_inflow.to(device),
            hematocrit=self.hematocrit.to(device),
            capillary_mask=self.capillary_mask.to(device),
            q_min_capillary=self.q_min_capillary.to(device),
            d_init=self.d_init.to(device),
            budget=self.budget.to(device),
        )

    def slice(self, idx) -> "MicrovascularBatch":
        return replace(
            self,
            coords=self.coords[idx],
            edge_index=self.edge_index[idx],
            lengths=self.lengths[idx],
            node_mask=self.node_mask[idx],
            edge_mask=self.edge_mask[idx],
            fixed_mask=self.fixed_mask[idx],
            bc_pressure=self.bc_pressure[idx],
            node_inflow=self.node_inflow[idx],
            hematocrit=self.hematocrit[idx],
            capillary_mask=self.capillary_mask[idx],
            q_min_capillary=self.q_min_capillary[idx],
            d_init=self.d_init[idx],
            budget=self.budget[idx],
        )

    def coordinates(self) -> MaterialCoordinates:
        return MaterialCoordinates(
            lengths=self.lengths,
            budget=self.budget,
            edge_mask=self.edge_mask,
            exponent=2.0,
            native_min=self.d_min,
            native_max=self.d_max,
            coefficient=math.pi / 4.0,
        )


def apparent_viscosity_cp(
    diameter_um: torch.Tensor,
    hematocrit: torch.Tensor,
    *,
    in_vivo: bool = True,
    vplas_cp: float = SECOMB_VPLAS_CP,
    mcvcorr: float = SECOMB_MCVCORR,
    optw: float = SECOMB_OPTW,
) -> torch.Tensor:
    """Exact Pries et al. (1994) / Secomb NetFlowV2 `viscor.cpp` apparent blood viscosity [cP]."""
    d = diameter_um.double().clamp_min(2.0)
    h = hematocrit.double().clamp(0.0, 0.75)
    d_corr = d * (mcvcorr if in_vivo else 1.0)
    denom_c = 1.0 + 1.0e-11 * d_corr.pow(12.0)
    inv_denom_c = 1.0 / denom_c
    c_exp = (0.8 + torch.exp(-0.075 * d_corr)) * (-1.0 + inv_denom_c) + inv_denom_c
    hdfac = ((1.0 - h).pow(c_exp) - 1.0) / ((1.0 - 0.45) ** c_exp - 1.0)

    if in_vivo:
        # Exact viscor.cpp in-vivo formulation (viscpar = 6.0, -0.085, 3.2, -2.44, -0.06, 0.645)
        eta45 = 6.0 * torch.exp(-0.085 * d_corr) + 3.2 - 2.44 * torch.exp(-0.06 * d_corr.pow(0.645))
        d_eff_ratio = d_corr / (d_corr - optw).clamp_min(0.25)
        f_esl = d_eff_ratio.square()
        eta_rel = (1.0 + (eta45 - 1.0) * hdfac * f_esl) * f_esl
    else:
        # Pries et al. (1994) in-vitro formulation (220 * exp(-1.3 D) + 3.2 - 2.44 * exp(-0.06 D^0.645))
        eta45 = 220.0 * torch.exp(-1.3 * d_corr) + 3.2 - 2.44 * torch.exp(-0.06 * d_corr.pow(0.645))
        eta_rel = 1.0 + (eta45 - 1.0) * hdfac
    return vplas_cp * eta_rel


def conductance_nl_min_mmhg(
    diameter_um: torch.Tensor,
    lengths_um: torch.Tensor,
    hematocrit: torch.Tensor,
    edge_mask: torch.Tensor,
    *,
    in_vivo: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute segment hydraulic conductance G_e [nl/(min*mmHg)] and apparent viscosity [cP]."""
    mu = apparent_viscosity_cp(diameter_um, hematocrit, in_vivo=in_vivo)
    safe_l = torch.where(edge_mask, lengths_um.double(), 1.0)
    g = POISEUILLE_UNIT_FACTOR * diameter_um.double().pow(4.0) / (mu * safe_l)
    return torch.where(edge_mask, g, 0.0), torch.where(edge_mask, mu, 0.0)


def effective_conductance_elasticity(diameter_um: torch.Tensor, hematocrit: torch.Tensor, *, in_vivo: bool = True) -> torch.Tensor:
    """Compute local elasticity kappa_eff(D) = d log G / d log x = 2 - 0.5 * d log(mu)/d log(D).

    Proves mathematical non-reducibility to Newtonian power-law linear networks (kappa == 2.0).
    """
    d = diameter_um.double().detach().clone().requires_grad_(True)
    mu = apparent_viscosity_cp(d, hematocrit, in_vivo=in_vivo)
    dlogmu_dlogd = torch.autograd.grad(mu.log().sum(), d)[0] * d
    return (2.0 - 0.5 * dlogmu_dlogd).detach()


def solve_microvascular_flow(
    diameter_um: torch.Tensor,
    batch: MicrovascularBatch,
    *,
    occluded_edge_mask: torch.Tensor | None = None,
    d_occlude_ratio: float = 0.05,
) -> dict[str, torch.Tensor]:
    """Exact Tier-1 batched float64 SPD Poiseuille solver with non-Newtonian viscosity."""
    em, nm = batch.edge_mask, batch.node_mask
    d = diameter_um.double()
    if occluded_edge_mask is not None:
        d = torch.where(occluded_edge_mask & em, (d * d_occlude_ratio).clamp_min(1.5), d)

    g, mu = conductance_nl_min_mmhg(d, batch.lengths, batch.hematocrit, em, in_vivo=batch.in_vivo)
    B, N = nm.shape
    u, v = batch.edge_index[:, 0], batch.edge_index[:, 1]
    u_safe = torch.where(em, u, 0)
    v_safe = torch.where(em, v, 0)

    # Assemble batched Laplacian L_G: (B, N, N)
    L = torch.zeros((B, N, N), dtype=torch.float64, device=d.device)
    idx_b = torch.arange(B, device=d.device)[:, None].expand_as(u_safe)
    L.index_put_((idx_b, u_safe, u_safe), g, accumulate=True)
    L.index_put_((idx_b, v_safe, v_safe), g, accumulate=True)
    L.index_put_((idx_b, u_safe, v_safe), -g, accumulate=True)
    L.index_put_((idx_b, v_safe, u_safe), -g, accumulate=True)

    fixed = batch.fixed_mask & nm
    free = nm & ~fixed
    p_bc = torch.where(fixed, batch.bc_pressure.double(), 0.0)
    # RHS for free nodes: q_in - L_{free, fixed} P_bc
    rhs = torch.where(free, batch.node_inflow.double() - (L @ p_bc.unsqueeze(-1)).squeeze(-1), 0.0)
    # Enforce Dirichlet rows/cols cleanly + identity on fixed/padding nodes
    free_f = free.to(torch.float64)
    A = L * (free_f[:, :, None] * free_f[:, None, :]) + torch.diag_embed(1.0 - free_f)
    p_free = torch.linalg.solve(A, rhs.unsqueeze(-1)).squeeze(-1)
    pressures = torch.where(fixed, p_bc, torch.where(free, p_free, 0.0))

    p_u = pressures.gather(1, u_safe)
    p_v = pressures.gather(1, v_safe)
    dp = torch.where(em, p_u - p_v, 0.0)
    flow = g * dp                                 # [nl/min], positive u -> v
    dissipation = (flow * dp).sum(dim=-1)         # [nl*mmHg/min] proportional to viscous power
    shear = torch.where(em, SHEAR_UNIT_FACTOR * d * dp.abs() / batch.lengths.double().clamp_min(1e-9), 0.0)

    # Mass conservation residual on free interior nodes: sum_{out} Q - sum_{in} Q - node_inflow
    net_out = torch.zeros((B, N), dtype=torch.float64, device=d.device)
    net_out.index_put_((idx_b, u_safe), flow, accumulate=True)
    net_out.index_put_((idx_b, v_safe), -flow, accumulate=True)
    mass_res = torch.where(free, (net_out - batch.node_inflow.double()).abs(), 0.0).amax(dim=-1)

    # Capillary perfusion deficit: max(0, q_min - |Q_e|) on capillary_mask
    cap = batch.capillary_mask & em
    cap_deficit = torch.where(cap, (batch.q_min_capillary.double() - flow.abs()).clamp_min(0.0), 0.0)
    max_cap_deficit = cap_deficit.amax(dim=-1)
    cap_feasible = max_cap_deficit <= 1e-6

    return {
        "P": pressures,
        "Q": flow,
        "dP": dp,
        "G": g,
        "mu_cp": mu,
        "shear_dyn_cm2": shear,
        "dissipation": dissipation,
        "mass_residual": mass_res,
        "cap_deficit": cap_deficit,
        "max_cap_deficit": max_cap_deficit,
        "cap_feasible": cap_feasible,
    }


def score_microvascular(
    shares: torch.Tensor,
    batch: MicrovascularBatch,
    *,
    perf_weight: float = 500.0,
    smooth_tau: float = 0.05,
    occluded_edge_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Differentiable GenFP objective: pumping power [nW] + capillary perfusion penalty."""
    chart = batch.coordinates()
    d = chart.to_native(shares)
    sol = solve_microvascular_flow(d, batch, occluded_edge_mask=occluded_edge_mask)
    power_nw = sol["dissipation"] * POWER_NW_PER_NL_MMHG_MIN
    cap = batch.capillary_mask & batch.edge_mask
    q_scale = batch.q_min_capillary.double().clamp_min(0.1)
    rel_def = torch.where(cap, (batch.q_min_capillary.double() - sol["Q"].abs()) / q_scale, -10.0)
    pen = torch.where(cap, torch.nn.functional.softplus(rel_def / smooth_tau).mul(smooth_tau).square(), 0.0).sum(dim=-1)
    total = power_nw + perf_weight * pen
    return {
        "total": total,
        "power_nw": power_nw,
        "dissipation": sol["dissipation"],
        "perfusion_penalty": pen,
        "max_cap_deficit": sol["max_cap_deficit"],
        "cap_feasible": sol["cap_feasible"],
        "mass_residual": sol["mass_residual"],
    }


def run_pries_secomb_adaptation(
    batch: MicrovascularBatch,
    *,
    steps: int = 15,
    step_size: float = 0.15,
    k_metabolic: float = 2.0,
    k_conducted: float = 3.0,
    use_conducted: bool = True,
    occluded_edge_mask: torch.Tensor | None = None,
) -> dict:
    """Pries, Secomb & Gaehtgens (1998) structural adaptation baseline under fixed lumen volume.

    Compares shear-only (`use_conducted=False, k_metabolic=0`) — which exhibits classic
    A-V Shunt Collapse — against metabolic + retrograde conducted signaling (`use_conducted=True`).
    """
    from src.box_softmax import box_softmax

    chart = batch.coordinates()
    x = chart.to_shares(batch.d_init)
    x = x / x.sum(dim=-1, keepdim=True)
    em, nm = batch.edge_mask, batch.node_mask
    B, N = nm.shape
    # Calibrate metabolic reference flow Q_ref to each graph's median target capillary floor
    q_ref = torch.where(batch.capillary_mask & em, batch.q_min_capillary.double(), 0.0).amax(dim=-1, keepdim=True).clamp_min(1.0)

    history = []
    for step in range(steps + 1):
        d = chart.to_native(x)
        sol = solve_microvascular_flow(d, batch, occluded_edge_mask=occluded_edge_mask)
        sc = score_microvascular(x, batch, occluded_edge_mask=occluded_edge_mask)
        history.append({
            "step": step,
            "power_nw": sc["power_nw"].tolist(),
            "dissipation": sol["dissipation"].tolist(),
            "max_cap_deficit": sol["max_cap_deficit"].tolist(),
            "cap_feasible": sol["cap_feasible"].tolist(),
            "total": sc["total"].tolist(),
        })
        if step == steps:
            break

        # S_shear = log(tau + tau_ref)
        s_shear = torch.log(sol["shear_dyn_cm2"] + 0.103)
        # S_metabolic = k_m * log(1 + Q_ref / (|Q| + eps)) weighted on capillary & low-flow vessels
        s_met = k_metabolic * torch.log(1.0 + q_ref / (sol["Q"].abs() + 1e-3))

        # S_conducted: retrograde flow-DAG conduction of downstream capillary hypoxia
        s_cond = torch.zeros_like(s_shear)
        if use_conducted and k_conducted > 0.0:
            q_val = sol["Q"]
            u, v = batch.edge_index[:, 0], batch.edge_index[:, 1]
            for b in range(B):
                m_e = em[b].nonzero().flatten().tolist()
                p_b = sol["P"][b].detach().cpu().numpy()
                q_b = q_val[b].detach().cpu().numpy()
                cap_b = (batch.capillary_mask[b] & em[b]).detach().cpu().numpy()
                def_b = sol["cap_deficit"][b].detach().cpu().numpy()
                qmin_b = batch.q_min_capillary[b].detach().cpu().numpy()
                u_b = u[b].detach().cpu().numpy()
                v_b = v[b].detach().cpu().numpy()

                rho = np.zeros(N, dtype=np.float64)
                inflow = np.zeros(N, dtype=np.float64)
                upstream_edges: list[list[tuple[int, int, float]]] = [[] for _ in range(N)]
                edge_lam = np.zeros(em.size(1), dtype=np.float64)
                for e_idx in m_e:
                    f = abs(float(q_b[e_idx]))
                    src, dst = (int(u_b[e_idx]), int(v_b[e_idx])) if q_b[e_idx] >= 0 else (int(v_b[e_idx]), int(u_b[e_idx]))
                    if f > 1e-12:
                        inflow[dst] += f
                        upstream_edges[dst].append((src, e_idx, f))
                    if cap_b[e_idx]:
                        # Smooth safety margin stimulation even near floor (physiological O2 reserve)
                        need = max(0.0, (1.15 * float(qmin_b[e_idx]) - f) / max(float(qmin_b[e_idx]), 0.1))
                        if need > 0.0:
                            edge_lam[e_idx] += need
                            rho[src] += need

                lam = rho.copy()
                order = np.argsort(p_b)
                for node in order:
                    if lam[node] <= 0.0 or inflow[node] <= 1e-12:
                        continue
                    for src, e_idx, f in upstream_edges[node]:
                        contrib = lam[node] * (f / (inflow[node] + 1e-12))
                        edge_lam[e_idx] += contrib
                        lam[src] += contrib
                s_cond[b] = torch.from_numpy(k_conducted * np.log1p(2.0 * edge_lam)).to(device=x.device, dtype=x.dtype)

        signal = torch.where(em, s_shear + s_met + s_cond, 0.0)
        mean_sig = signal.sum(dim=-1, keepdim=True) / em.sum(dim=-1, keepdim=True).clamp_min(1)
        action = torch.where(em, step_size * (signal - mean_sig), 0.0)
        logits = torch.where(em, x.clamp_min(1e-15).log() + action, 0.0)
        x = box_softmax(logits, chart)

    return {"final_shares": x, "history": history}


def run_microvascular_mirror_descent(
    batch: MicrovascularBatch,
    *,
    steps: int = 15,
    lr: float = 0.25,
    occluded_edge_mask: torch.Tensor | None = None,
) -> dict:
    """Exact-gradient mirror descent (analytical Unit anchor) on BoxSoftmax manifold."""
    from src.box_softmax import box_softmax

    chart = batch.coordinates()
    x = chart.to_shares(batch.d_init)
    x = x / x.sum(dim=-1, keepdim=True)
    em = batch.edge_mask
    history = []
    for step in range(steps + 1):
        with torch.enable_grad():
            x_req = x.detach().clone().requires_grad_(True)
            sc = score_microvascular(x_req, batch, occluded_edge_mask=occluded_edge_mask)
            grad = torch.autograd.grad(sc["total"].sum(), x_req)[0]
        history.append({
            "step": step,
            "power_nw": sc["power_nw"].detach().tolist(),
            "max_cap_deficit": sc["max_cap_deficit"].detach().tolist(),
            "cap_feasible": sc["cap_feasible"].detach().tolist(),
            "total": sc["total"].detach().tolist(),
        })
        if step == steps:
            break
        # Normalized negative gradient step in log-share space
        g = torch.where(em, grad, 0.0)
        scale = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        action = torch.where(em, -lr * (g / scale), 0.0)
        logits = torch.where(em, x.clamp_min(1e-15).log() + action, 0.0)
        x = box_softmax(logits, chart).detach()
    return {"final_shares": x, "history": history}


def parse_secomb_network_dat(path: Path) -> MicrovascularBatch:
    """Parse real Secomb NetFlowV2 rat mesentery `network.dat` into a single-graph MicrovascularBatch.

    Strictly designated as a READ-ONLY ZERO-SHOT REAL ANATOMICAL HOLDOUT.
    """
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    idx = 0
    # Find "<n_seg> total number of segments"
    while idx < len(lines) and "total number of segments" not in lines[idx].lower():
        idx += 1
    n_seg = int(lines[idx].split()[0])
    idx += 2  # skip column header

    raw_segs = []
    for _ in range(n_seg):
        parts = lines[idx].split()
        # SegName Type StartNode EndNode Diam Flow[nl/min] Hd [*]
        raw_segs.append((int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]),
                         float(parts[4]), float(parts[5]), float(parts[6])))
        idx += 1

    # Nodes section: "<n_nod> number of nodes"
    while idx < len(lines) and "number of nodes" not in lines[idx].lower():
        idx += 1
    n_nod = int(lines[idx].split()[0])
    idx += 2  # skip "Name x y z"

    node_id_to_idx = {}
    coords = np.zeros((n_nod, 3), dtype=np.float64)
    for k in range(n_nod):
        parts = lines[idx].split()
        nid = int(parts[0])
        node_id_to_idx[nid] = k
        coords[k] = [float(parts[1]), float(parts[2]), float(parts[3])]
        idx += 1

    # Boundary nodes section: "<n_bc> Total number of boundary nodes"
    while idx < len(lines) and "boundary nodes" not in lines[idx].lower():
        idx += 1
    n_bc = int(lines[idx].split()[0])
    idx += 2  # skip header

    fixed_mask = np.zeros(n_nod, dtype=bool)
    bc_pressure = np.zeros(n_nod, dtype=np.float64)
    node_inflow = np.zeros(n_nod, dtype=np.float64)
    for _ in range(n_bc):
        parts = lines[idx].split()
        nid, bctyp, val = int(parts[0]), int(parts[1]), float(parts[2])
        if nid in node_id_to_idx:
            ni = node_id_to_idx[nid]
            if bctyp == 0:
                fixed_mask[ni] = True
                bc_pressure[ni] = val
            elif bctyp == 2:
                node_inflow[ni] += val
        idx += 1

    # Build edge arrays; compute Euclidean segment lengths in um
    edge_u = np.zeros(n_seg, dtype=np.int64)
    edge_v = np.zeros(n_seg, dtype=np.int64)
    lengths = np.zeros(n_seg, dtype=np.float64)
    d_init = np.zeros(n_seg, dtype=np.float64)
    q_obs = np.zeros(n_seg, dtype=np.float64)
    hd = np.zeros(n_seg, dtype=np.float64)
    for e_i, (_, _, u_id, v_id, diam, q_fl, h_d) in enumerate(raw_segs):
        ui, vi = node_id_to_idx[u_id], node_id_to_idx[v_id]
        edge_u[e_i], edge_v[e_i] = ui, vi
        lengths[e_i] = max(float(np.linalg.norm(coords[ui] - coords[vi])), 1.0)
        d_init[e_i] = diam
        q_obs[e_i] = abs(q_fl)
        hd[e_i] = np.clip(h_d, 0.05, 0.65)

    # Identify distal capillary segments anatomically: D_init <= 10.0 um and observed |Q| >= 0.2 nl/min
    cap_mask = (d_init <= 10.0) & (q_obs >= 0.2)
    q_min_cap = np.where(cap_mask, 0.5 * q_obs, 0.0)
    budget = float(np.sum((math.pi / 4.0) * lengths * (d_init ** 2)))

    return MicrovascularBatch(
        coords=torch.from_numpy(coords).unsqueeze(0),
        edge_index=torch.from_numpy(np.stack([edge_u, edge_v], axis=0)).unsqueeze(0),
        lengths=torch.from_numpy(lengths).unsqueeze(0),
        node_mask=torch.ones((1, n_nod), dtype=torch.bool),
        edge_mask=torch.ones((1, n_seg), dtype=torch.bool),
        fixed_mask=torch.from_numpy(fixed_mask).unsqueeze(0),
        bc_pressure=torch.from_numpy(bc_pressure).unsqueeze(0),
        node_inflow=torch.from_numpy(node_inflow).unsqueeze(0),
        hematocrit=torch.from_numpy(hd).unsqueeze(0),
        capillary_mask=torch.from_numpy(cap_mask).unsqueeze(0),
        q_min_capillary=torch.from_numpy(q_min_cap).unsqueeze(0),
        d_init=torch.from_numpy(d_init).unsqueeze(0),
        budget=torch.tensor([budget], dtype=torch.float64),
        d_min=3.5,
        d_max=max(65.0, float(d_init.max()) * 1.2),
        in_vivo=True,
    )


def generate_synthetic_microvascular_dataset(
    *,
    num_graphs: int,
    n_min: int,
    n_max: int,
    seed: int,
    multi_pressure_shunt: bool = True,
    hematocrit: float = SECOMB_DEFAULT_HD,
) -> MicrovascularBatch:
    """Generate deterministic planar microvascular beds with A-V pressure gradients & capillary floors.

    Each graph is a 2D planar capillary bed (Delaunay + selective pruning) spanning [0, 1200] x [0, 900] um:
    - 1-2 arteriolar inlets on the left boundary at distinct arterial pressures (e.g. 55 & 42 mmHg when
      `multi_pressure_shunt=True`, creating multi-source A-V shunt competition analogous to unequal-head WDN);
    - 1-2 venular outlets on the right boundary at 12-16 mmHg;
    - A realistic short A-V shunt path plus distal tissue capillaries whose perfusion floor is calibrated
      to 60% of each capillary's feasible reference flow (guaranteeing a non-empty feasible set!).
    """
    rng = np.random.default_rng(seed)
    items = []
    max_n, max_e = 0, 0
    from scipy.spatial import Delaunay

    for g_idx in range(num_graphs):
        n = int(rng.integers(n_min, n_max + 1))
        # Stratified x-coordinates so arteriolar inlets (left), capillary bed (mid), venular outlets (right)
        xs = rng.uniform(80.0, 1120.0, size=n)
        ys = rng.uniform(60.0, 840.0, size=n)
        # Place 2 arteriolar inlets on left and 2 venular outlets on right
        xs[0], ys[0] = 0.0, rng.uniform(180.0, 360.0)
        xs[1], ys[1] = 0.0, rng.uniform(540.0, 720.0)
        xs[2], ys[2] = 1200.0, rng.uniform(180.0, 360.0)
        xs[3], ys[3] = 1200.0, rng.uniform(540.0, 720.0)
        pts = np.stack([xs, ys], axis=1)
        tri = Delaunay(pts)
        edge_set = set()
        for simp in tri.simplices:
            for a, b in ((simp[0], simp[1]), (simp[1], simp[2]), (simp[2], simp[0])):
                edge_set.add((min(int(a), int(b)), max(int(a), int(b))))
        G = nx.Graph()
        G.add_nodes_from(range(n))
        for a, b in sorted(edge_set):
            dist = float(np.linalg.norm(pts[a] - pts[b]))
            G.add_edge(a, b, length=max(dist, 30.0))

        # Prune excess high-degree triangulation edges while keeping 2-edge-connected capillary loops
        edges_list = list(G.edges())
        rng.shuffle(edges_list)
        target_e = max(int(1.65 * n), n + 4)
        for a, b in edges_list:
            if G.number_of_edges() <= target_e:
                break
            if G.degree(a) <= 2 or G.degree(b) <= 2:
                continue
            G.remove_edge(a, b)
            if not nx.is_connected(G):
                G.add_edge(a, b, length=max(float(np.linalg.norm(pts[a] - pts[b])), 30.0))

        edges = sorted(G.edges())
        m = len(edges)
        max_n, max_e = max(max_n, n), max(max_e, m)
        edge_u = np.array([a for a, _ in edges], dtype=np.int64)
        edge_v = np.array([b for _, b in edges], dtype=np.int64)
        lengths = np.array([G[a][b]["length"] for a, b in edges], dtype=np.float64)

        coords3 = np.concatenate([pts, np.full((n, 1), 10.0)], axis=1)
        fixed_mask = np.zeros(n, dtype=bool)
        bc_pressure = np.zeros(n, dtype=np.float64)
        fixed_mask[[0, 1, 2, 3]] = True
        if multi_pressure_shunt:
            bc_pressure[0] = float(rng.uniform(52.0, 62.0))
            bc_pressure[1] = float(rng.uniform(36.0, 44.0))
            bc_pressure[2] = float(rng.uniform(10.0, 14.0))
            bc_pressure[3] = float(rng.uniform(14.0, 18.0))
        else:
            p_in = float(rng.uniform(46.0, 54.0))
            p_out = float(rng.uniform(12.0, 16.0))
            bc_pressure[0] = bc_pressure[1] = p_in
            bc_pressure[2] = bc_pressure[3] = p_out

        # Initial uniform-diameter anatomical state (~10 um) to compute feasible reference perfusion
        d_init = np.full(m, 10.0, dtype=np.float64)
        hd_arr = np.full(m, hematocrit, dtype=np.float64)
        budget = float(np.sum((math.pi / 4.0) * lengths * (d_init ** 2)))

        # Identify distal capillary segments (neither endpoint is a boundary inlet/outlet)
        mid_x = 0.5 * (xs[edge_u] + xs[edge_v])
        cap_mask = (edge_u >= 4) & (edge_v >= 4) & (mid_x >= 250.0) & (mid_x <= 950.0)
        if not cap_mask.any():
            cap_mask = (edge_u >= 4) & (edge_v >= 4)

        # Solve reference flow once to set strictly feasible perfusion floor (60% of initial flow)
        probe = MicrovascularBatch(
            coords=torch.from_numpy(coords3).unsqueeze(0),
            edge_index=torch.from_numpy(np.stack([edge_u, edge_v], axis=0)).unsqueeze(0),
            lengths=torch.from_numpy(lengths).unsqueeze(0),
            node_mask=torch.ones((1, n), dtype=torch.bool),
            edge_mask=torch.ones((1, m), dtype=torch.bool),
            fixed_mask=torch.from_numpy(fixed_mask).unsqueeze(0),
            bc_pressure=torch.from_numpy(bc_pressure).unsqueeze(0),
            node_inflow=torch.zeros((1, n), dtype=torch.float64),
            hematocrit=torch.from_numpy(hd_arr).unsqueeze(0),
            capillary_mask=torch.from_numpy(cap_mask).unsqueeze(0),
            q_min_capillary=torch.zeros((1, m), dtype=torch.float64),
            d_init=torch.from_numpy(d_init).unsqueeze(0),
            budget=torch.tensor([budget], dtype=torch.float64),
        )
        q_ref = solve_microvascular_flow(probe.d_init, probe)["Q"][0].abs().numpy()
        # Keep capillaries with nontrivial baseline perfusion as active service targets
        cap_active = cap_mask & (q_ref >= np.percentile(q_ref[cap_mask], 25.0)) & (q_ref > 0.05)
        q_min_cap = np.where(cap_active, 0.65 * q_ref, 0.0)

        items.append((coords3, edge_u, edge_v, lengths, fixed_mask, bc_pressure, hd_arr, cap_active, q_min_cap, d_init, budget))

    # Collate with zero-padding matching GraphBatch / WaterNetworkBatch conventions
    B = len(items)
    coords_t = torch.zeros((B, max_n, 3), dtype=torch.float64)
    edge_idx_t = torch.zeros((B, 2, max_e), dtype=torch.long)
    lengths_t = torch.zeros((B, max_e), dtype=torch.float64)
    node_mask_t = torch.zeros((B, max_n), dtype=torch.bool)
    edge_mask_t = torch.zeros((B, max_e), dtype=torch.bool)
    fixed_mask_t = torch.zeros((B, max_n), dtype=torch.bool)
    bc_p_t = torch.zeros((B, max_n), dtype=torch.float64)
    inflow_t = torch.zeros((B, max_n), dtype=torch.float64)
    hd_t = torch.zeros((B, max_e), dtype=torch.float64)
    cap_mask_t = torch.zeros((B, max_e), dtype=torch.bool)
    qmin_t = torch.zeros((B, max_e), dtype=torch.float64)
    dinit_t = torch.zeros((B, max_e), dtype=torch.float64)
    budget_t = torch.zeros((B,), dtype=torch.float64)

    for i, (c3, eu, ev, l, fm, bp, hd_a, cm, qm, di, bgt) in enumerate(items):
        n, m = c3.shape[0], l.shape[0]
        coords_t[i, :n] = torch.from_numpy(c3)
        edge_idx_t[i, 0, :m] = torch.from_numpy(eu)
        edge_idx_t[i, 1, :m] = torch.from_numpy(ev)
        lengths_t[i, :m] = torch.from_numpy(l)
        node_mask_t[i, :n] = True
        edge_mask_t[i, :m] = True
        fixed_mask_t[i, :n] = torch.from_numpy(fm)
        bc_p_t[i, :n] = torch.from_numpy(bp)
        hd_t[i, :m] = torch.from_numpy(hd_a)
        cap_mask_t[i, :m] = torch.from_numpy(cm)
        qmin_t[i, :m] = torch.from_numpy(qm)
        dinit_t[i, :m] = torch.from_numpy(di)
        budget_t[i] = bgt

    return MicrovascularBatch(
        coords=coords_t, edge_index=edge_idx_t, lengths=lengths_t,
        node_mask=node_mask_t, edge_mask=edge_mask_t,
        fixed_mask=fixed_mask_t, bc_pressure=bc_p_t, node_inflow=inflow_t,
        hematocrit=hd_t, capillary_mask=cap_mask_t, q_min_capillary=qmin_t,
        d_init=dinit_t, budget=budget_t,
        d_min=3.5, d_max=60.0, in_vivo=True,
    )


def select_thrombosis_events(batch: MicrovascularBatch, *, top_k_per_graph: int = 3) -> list[dict]:
    """Identify high-impact non-bridge feeding vessels whose thrombosis causes recoverable hypoxia."""
    sol0 = solve_microvascular_flow(batch.d_init, batch)
    events = []
    for i in range(batch.batch_size):
        one = batch.slice(slice(i, i + 1))
        em = one.edge_mask[0]
        m = int(em.sum().item())
        q_abs = sol0["Q"][i, :m].abs()
        # Exclude direct capillary target edges; target upstream feeding vessels (non-bridges)
        G = nx.Graph()
        G.add_nodes_from(range(int(one.node_mask[0].sum().item())))
        eu = one.edge_index[0, 0, :m].tolist()
        ev = one.edge_index[0, 1, :m].tolist()
        for e_idx, (a, b) in enumerate(zip(eu, ev)):
            G.add_edge(a, b, idx=e_idx)
        bridges = {G[a][b]["idx"] for a, b in nx.bridges(G)}
        candidates = sorted(
            [e for e in range(m) if e not in bridges and not bool(one.capillary_mask[0, e].item())],
            key=lambda e: -float(q_abs[e].item()),
        )
        picked = 0
        for e_idx in candidates:
            occ = torch.zeros_like(one.edge_mask)
            occ[0, e_idx] = True
            sol_occ = solve_microvascular_flow(one.d_init, one, occluded_edge_mask=occ)
            if float(sol_occ["max_cap_deficit"][0].item()) > 1e-3:
                events.append({
                    "graph_idx": i,
                    "occluded_edge": int(e_idx),
                    "baseline_flow_nl_min": float(q_abs[e_idx].item()),
                    "post_thrombosis_max_deficit_nl_min": float(sol_occ["max_cap_deficit"][0].item()),
                    "n_hypoxic_capillaries": int((sol_occ["cap_deficit"][0] > 1e-6).sum().item()),
                })
                picked += 1
                if picked >= top_k_per_graph:
                    break
    return events

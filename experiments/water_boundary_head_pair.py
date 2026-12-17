"""Synthetic head interventions with matched material states and exact direction witnesses."""

from dataclasses import replace
import argparse
from pathlib import Path

import numpy as np
import torch

from benchmark_np_water_anchors import water_score
from run_neural_physarum_v2 import _chunks
from src.determinism import batch_fingerprint, enable_strict_determinism
from src.hanoi_hydraulics import (HANOI_COST_COEFF, HANOI_COST_GAMMA, HW_ALPHA, HW_BETA, HW_KAPPA,
                                 HW_OMEGA_EPANET, WaterNetworkBatch, generate_synthetic_water_dataset,
                                 solve_hazen_williams)
from src.neural_physarum_v2 import uniform_native_shares
from src.physical_observables import prepare_topology
from src.transport_feedback import HydraulicTransportFeedback
from train_np_water_anchors import SERVICE_TOL_M


SPECS = {"train": (64, 18, 26, 11176), "validation": (20, 18, 26, 21176),
         "id": (24, 18, 26, 31276), "ood": (16, 38, 46, 41276)}
POOL = {"id": 72, "ood": 96}
ADAPTER = HydraulicTransportFeedback(lambda_fail=0.)
MIN_RELATIVE_GAIN = 2e-4


def move_material(x, give, take, amount):
    receiver = torch.nn.functional.one_hot(give, x.size(-1)).to(x)
    donor = torch.nn.functional.one_hot(take, x.size(-1)).to(x)
    return x + amount[:, None] * (receiver - donor)


@torch.enable_grad()
def dissipation_gradient(x, chart, graph):
    z = x.detach().requires_grad_()
    y = water_score(z, chart, graph, ADAPTER)["nom_diss_kw"]
    return y.detach(), torch.autograd.grad(y.sum(), z)[0].detach()


def verify_toy():
    length = 120.
    scale = (HW_OMEGA_EPANET * length / 130.**HW_ALPHA)**(HANOI_COST_GAMMA/HW_KAPPA)
    dtype = torch.float64
    mask = torch.ones((1, 2), dtype=torch.bool)
    tensor = lambda v: torch.tensor(v, dtype=dtype)
    eq = WaterNetworkBatch(edge_index=torch.tensor([[[0, 1], [2, 2]]]), lengths=tensor([[length, length]]),
                           roughness=tensor([[130., 130.]]), demands=tensor([[[0., 0., 2.]]]),
                           res_idx=torch.tensor([0]), res_head=tensor([119.5]), h_min=tensor([110.]),
                           budget=tensor([HANOI_COST_COEFF * length * scale]),
                           node_mask=torch.ones((1, 3), dtype=torch.bool), edge_mask=mask, non_bridge_mask=mask,
                           res_mask=torch.tensor([[True, True, False]]), res_heads_node=tensor([[119.5,119.5,0.]]))
    varied = replace(eq, res_heads_node=tensor([[112.,127.,0.]]))
    chart = ADAPTER.coordinates(eq)
    x = tensor([[.35,.65]])
    d = tensor([[1.,-1.]])
    rows = []
    for graph in (eq, varied):
        chart.require_feasible(x, atol=1e-12)
        _, g = dissipation_gradient(x, chart, graph)
        s, hi, lo = [water_score(y, chart, graph, ADAPTER) for y in (x, x+1e-6*d, x-1e-6*d)]
        if max(m["nom_max_deficit"].item() for m in (s, hi, lo)) > SERVICE_TOL_M:
            raise ValueError("Two-pipe reference failed common pressure service")
        analytic = (g*d).sum().item()
        secant = (hi["nom_diss_kw"] - lo["nom_diss_kw"]).item()/2e-6
        if abs(analytic-secant) > 1e-4:
            raise ValueError("Toy derivative and exact finite difference disagree")
        rows.append({"gain_derivative": analytic, "finite_difference": secant,
                     "min_pressure_m": s["nom_min_pressure"].item(), "diss_kw": s["nom_diss_kw"].item()})
    if rows[0]["gain_derivative"] < 0 or rows[1]["gain_derivative"] > 0:
        raise ValueError(f"Reference nominal sign flip didn't reproduce: {rows}")
    return rows


@torch.no_grad()
def paired_panel(spec):
    count, lo, hi, seed = spec
    raw = generate_synthetic_water_dataset(count, lo, hi, num_scenarios=2, seed=seed, dtype=torch.float64)
    rng = np.random.default_rng(seed + 100)
    res = raw.effective_res_mask()
    delta = torch.zeros_like(raw.node_mask, dtype=torch.float64)
    for i in range(count):
        dist = (raw.coords[i] - raw.coords[i, raw.res_idx[i]]).square().sum(-1)
        second = dist.masked_fill(~raw.node_mask[i] | res[i], -1.).argmax()
        spread = float(rng.uniform(12., 19.)) * float(rng.choice([-1, 1]))
        delta[i, raw.res_idx[i]], delta[i, second] = spread, -spread
        res[i, second] = True
    eq = replace(raw, demands=raw.demands.masked_fill(res[:, None], 0.), res_mask=res)
    eq = replace(eq, non_bridge_mask=prepare_topology(eq).admissible_closure)
    chart = ADAPTER.coordinates(eq)
    x = uniform_native_shares(chart)
    heads = solve_hazen_williams(chart.to_native(x), eq)["H"]
    minimum = heads.masked_fill(~(eq.node_mask & ~res)[:, None], torch.inf).amin((1, 2))
    drop = eq.res_head - minimum
    target = x.new_tensor(rng.uniform(64., 70., count))
    if not (drop > 0.).all():
        raise ValueError("Unable to calibrate common demand under equal head")
    factor = ((eq.res_head - target)/drop).pow(HW_BETA)
    eq = replace(eq, demands=eq.demands * factor[:, None, None])
    eq = replace(eq, res_heads_node=eq.effective_res_heads())
    alt = replace(eq, res_heads_node=eq.effective_res_heads() + delta)
    for g in (eq, alt):
        margin = water_score(x, chart, g, ADAPTER)["nom_max_deficit"]
        if not (margin <= SERVICE_TOL_M).all():
            raise ValueError(f"Unmatched start service: {margin.max().item():g}")
    return eq, alt


@torch.no_grad()
def choose_witnesses(eq, alt):
    result = []
    for a, b in zip(_chunks(eq, 8), _chunks(alt, 8), strict=True):
        chart = ADAPTER.coordinates(a)
        x = uniform_native_shares(chart)
        y0, g0 = dissipation_gradient(x, chart, a)
        y1, g1 = dissipation_gradient(x, chart, b)
        volume = (.25*torch.minimum((chart.upper-x)[:, :, None], (x-chart.lower)[:, None, :])).clamp(0., .005)
        p0 = (g0[:, :, None]-g0[:, None, :]) * volume / y0[:, None, None]
        p1 = (g1[:, :, None]-g1[:, None, :]) * volume / y1[:, None, None]
        relevant = (p0*p1 < 0.) & chart.edge_mask[:, :, None] & chart.edge_mask[:, None, :]
        strength = torch.minimum(p0.abs(), p1.abs()).masked_fill(~relevant, -1.)
        best = strength.flatten(1).argmax(-1)
        e = x.size(1)
        recv, donor = best // e, best % e
        ids = torch.arange(a.batch_size)
        amount = volume[ids, recv, donor]
        candidate = move_material(x, recv, donor, amount)
        chart.require_feasible(candidate, atol=1e-12)
        exact = tuple(water_score(candidate, chart, case, ADAPTER) for case in (a, b))
        observed = [exact[0]["nom_diss_kw"]/y0-1, exact[1]["nom_diss_kw"]/y1-1]
        for i in range(a.batch_size):
            dg = [p0[i, recv[i], donor[i]].item(), p1[i, recv[i], donor[i]].item()]
            dr = [o[i].item() for o in observed]
            valid = (strength[i, recv[i], donor[i]].item() >= MIN_RELATIVE_GAIN
                     and min(map(abs, dr)) >= MIN_RELATIVE_GAIN and all(u*v > 0. for u,v in zip(dg,dr))
                     and max(s["nom_max_deficit"][i].item() for s in exact) <= SERVICE_TOL_M)
            result.append({"graph": batch_fingerprint(a.slice(slice(i, i+1))),
                           "receiver": recv[i].item(), "donor": donor[i].item(), "volume": amount[i].item(),
                           "tangent_relative_gain": dg, "exact_relative_gain": dr, "valid": bool(valid)})
    return result


def save_panels(path: Path):
    torch.set_num_threads(1)
    enable_strict_determinism(11)
    fixture = verify_toy()
    output = {"toy": fixture, "splits": {}, "witnesses": {}, "candidate_counts": {}}
    for name, spec in SPECS.items():
        a, b = paired_panel((POOL.get(name, spec[0]), *spec[1:]))
        if name in POOL:
            pool = choose_witnesses(a, b)
            positive = [i for i, x in enumerate(pool) if x["valid"]]
            negative = [i for i, x in enumerate(pool) if not x["valid"]]
            take = spec[0]//2
            if min(len(positive), len(negative)) < take:
                raise ValueError(f"Insufficient physical stratum coverage for {name}: {len(positive)}/{len(pool)}")
            ids = sorted(positive[:take] + negative[:take])
            a, b = a.slice(torch.tensor(ids)), b.slice(torch.tensor(ids))
            output["witnesses"][name] = [pool[i] for i in ids]
            output["candidate_counts"][name] = {"pool": len(pool), "verified_flips": len(positive), "selected": ids}
            print(f"{name} directional witnesses={take}/{spec[0]} from {len(positive)}/{len(pool)}", flush=True)
        output["splits"][name] = {"eq": vars(a), "alt": vars(b),
                                  "digests": [batch_fingerprint(a), batch_fingerprint(b)]}
    print(f"toy={fixture}", flush=True)
    torch.save(output, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    save_panels(parser.parse_args().out)

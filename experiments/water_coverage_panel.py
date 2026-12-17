"""Independent synthetic larger/long-branch/multi-source water panels."""

from dataclasses import replace

import numpy as np
import torch

from src.box_softmax import box_softmax
from src.hanoi_hydraulics import HW_BETA, generate_synthetic_water_dataset, solve_hazen_williams
from src.neural_physarum_v2 import uniform_native_shares
from src.physical_observables import prepare_topology
from src.transport_feedback import HydraulicTransportFeedback


@torch.no_grad()
def coverage_panel(count, seed, device):
    raw = generate_synthetic_water_dataset(count, 34, 50, num_scenarios=2, seed=seed, dtype=torch.float64)
    rng = np.random.default_rng(seed + 501)
    lengths, res = raw.lengths.clone(), raw.effective_res_mask()
    elongated = []
    for i in range(count):
        bridge = (raw.edge_mask[i] & ~raw.non_bridge_mask[i]).nonzero().flatten()
        if bridge.numel():
            longest = bridge[raw.lengths[i, bridge].argsort()[-max(1, bridge.numel()//3):]]
            lengths[i, longest] *= rng.uniform(1.6, 2.4)
            elongated.append(longest.numel())
        else:
            elongated.append(0)
        if i % 2 == 0:
            distance = (raw.coords[i] - raw.coords[i, raw.res_idx[i]]).square().sum(-1)
            res[i, distance.masked_fill(~raw.node_mask[i] | res[i], -1.).argmax()] = True
    roughness = torch.from_numpy(rng.uniform(110., 145., size=lengths.shape)).to(lengths)
    ratio = (lengths * raw.edge_mask).sum(-1) / (raw.lengths * raw.edge_mask).sum(-1)
    graph = replace(raw, lengths=lengths, roughness=roughness, budget=raw.budget * ratio, res_mask=res,
                    demands=raw.demands.masked_fill(res[:, None], 0.)).to(device)
    top = prepare_topology(graph)
    graph = replace(graph, non_bridge_mask=top.admissible_closure)
    chart = HydraulicTransportFeedback().coordinates(graph)
    x0 = uniform_native_shares(chart)
    sol = solve_hazen_williams(chart.to_native(x0), graph)
    q = sol["Q"].abs().mean(1).masked_fill(~graph.edge_mask, 0.)
    mean_q = q.sum(-1, keepdim=True) / graph.edge_mask.sum(-1, keepdim=True)
    ref = box_softmax(torch.where(graph.edge_mask, x0, 1.).log() + .85 * (.25 + q / mean_q).log(), chart)
    d = chart.to_native(ref)
    heads = solve_hazen_williams(d, graph)["H"]
    users = graph.node_mask & ~graph.effective_res_mask()
    worst = heads.masked_fill(~users[:, None], torch.inf).amin((1, 2))
    margin = d.new_tensor(rng.uniform(1.2, 2.8, size=count))
    target = graph.h_min + margin
    drop = graph.res_head - worst
    if not (drop.isfinite().all() and (drop > 0).all()):
        raise ValueError("Cannot calibrate synthetic service from an invalid head drop")
    scale = ((graph.res_head - target) / drop).pow(HW_BETA)
    graph = replace(graph, demands=graph.demands * scale[:, None, None])
    after = solve_hazen_williams(d, graph)["H"].masked_fill(~users[:, None], torch.inf).amin((1, 2))
    initial = solve_hazen_williams(chart.to_native(x0), graph)["H"].masked_fill(~users[:, None], torch.inf).amin((1, 2))
    chart.require_feasible(ref, atol=1e-12)
    certified = after - graph.h_min
    if not ((certified >= 1.) & (certified <= 3.)).all():
        raise ValueError(f"Synthetic near-boundary material witness failed: {certified.tolist()}")
    return graph, {"seed": seed, "nodes": graph.node_mask.sum(-1).tolist(),
                   "sources": graph.effective_res_mask().sum(-1).tolist(), "long_pipes": elongated,
                   "allowed_faults": graph.non_bridge_mask.sum(-1).tolist(),
                   "witness_min_margin_m": certified.tolist(), "initial_min_margin_m": (initial-graph.h_min).tolist()}

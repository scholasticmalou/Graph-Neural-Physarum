from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from src.genfp_receiver_gnn import NeighborPairs, ReceiverGNN, propagate, receiver_context
from src.hanoi_hydraulics import compute_hanoi_objective, generate_synthetic_water_dataset, track_gga_calls
from src.neural_physarum_v2 import _EdgeNodeLayer, rollout
from src.physical_observables import Observations, prepare_topology
from src.transport_feedback import HydraulicTransportFeedback


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def device(request):
    torch.manual_seed(900)
    return request.param


def star(device):
    return SimpleNamespace(edge_index=torch.tensor([[[0, 0, 0, 0], [1, 2, 3, 0]]], device=device),
                           edge_mask=torch.tensor([[True, True, True, False]], device=device),
                           node_mask=torch.tensor([[True, True, True, True, False]], device=device))


def test_mean_is_exact_original(device):
    top = star(device)
    layer = _EdgeNodeLayer(3).to(device)
    edge = torch.randn(1, 4, 3, device=device) * top.edge_mask[..., None]
    node = torch.randn(1, 5, 3, device=device) * top.node_mask[..., None]
    for a, b in zip(propagate(layer, edge, node, top), layer(edge, node, top), strict=True):
        torch.testing.assert_close(a, b, atol=0., rtol=0.)


def test_compare_before_average_and_excludes_self(device):
    class SquareDifference(nn.Module):
        def forward(self, x):
            return x[..., 1:].square()

    top = star(device)
    e = torch.tensor([[[0.], [2.], [4.], [999.]]], device=device)
    n = torch.zeros(1, 5, 1, device=device)
    center, leaves = receiver_context(SimpleNamespace(node_update=SquareDifference()), e, n, top,
                                      NeighborPairs.make(top))
    torch.testing.assert_close(center.flatten(), e.new_tensor([10, 4, 10, 0]))
    torch.testing.assert_close(leaves, torch.zeros_like(leaves))


def test_compare_matches_edge_permutation_and_flip(device):
    top = star(device)
    model = ReceiverGNN("compare", width=4).to(device=device, dtype=torch.float64)
    edge = torch.randn(1, 4, 10, device=device, dtype=torch.float64)
    node = torch.randn(1, 5, 6, device=device, dtype=torch.float64)
    obs = Observations(edge, node, edge[..., 0], None)
    def run(data, topology):
        return model.bind(topology, .5)(data, topology, None, None, None, None)[0]
    a = run(obs, top)
    perm = torch.tensor([2, 3, 0, 1], device=device)
    top2 = SimpleNamespace(edge_index=top.edge_index[:, :, perm].flip(1), edge_mask=top.edge_mask[:, perm],
                           node_mask=top.node_mask)
    torch.testing.assert_close(run(replace(obs, edge=edge[:, perm]), top2), a[:, perm], atol=1e-12, rtol=0.)
    obs.edge[0, 3] = 1e5
    obs.node[0, 4] = 1e5
    torch.testing.assert_close(run(obs, top), a, atol=0., rtol=0.)


@pytest.mark.parametrize("mode", ["mean", "compare"])
def test_fault_weight_isolation_in_recurrent_history(device, mode):
    top = star(device)
    model = ReceiverGNN(mode, width=6).to(device=device, dtype=torch.float64)
    edge = torch.randn(1, 4, 10, device=device, dtype=torch.float64)
    node = torch.randn(1, 5, 6, device=device, dtype=torch.float64)
    edge[..., 2] = 0.
    obs = Observations(edge, node, edge[..., 2], None)
    shifted = replace(obs, edge=edge.clone(), node=node.clone())
    shifted.edge[0, 0, 5:] += 2.5
    shifted.node[0, 0, 4:] -= .4
    def run(weight, o):
        bound = model.bind(top, weight)
        h = None
        out = []
        for _ in range(3):
            a, h = bound(o, top, h, None, None, None)
            out.append(a)
        return torch.stack(out)
    torch.testing.assert_close(run(0., obs), run(0., shifted), atol=0., rtol=0.)
    assert (run(.5, obs) - run(.5, shifted)).abs().max() > 1e-7


def test_real_water_mixed_rollout_and_gradient(device):
    graph = generate_synthetic_water_dataset(num_graphs=1, n_min=8, n_max=8, seed=2202,
                                             num_scenarios=2, dtype=torch.float64).to(device)
    combo = graph.slice(torch.zeros(2, device=device, dtype=torch.long))
    adapter = HydraulicTransportFeedback()
    model = ReceiverGNN("compare", width=6).to(device=device, dtype=torch.float64)
    chart, top = adapter.coordinates(combo), prepare_topology(combo)
    with track_gga_calls() as calls:
        mixed = rollout(model.bind(top, [0., .5]), chart, combo, steps=3, topology=top)
    assert (calls.nominal_calls, calls.n1_calls) == (3, 0)
    topo1, chart1 = prepare_topology(graph), adapter.coordinates(graph)
    objectives = []
    for i, weight in enumerate((0., .5)):
        single = rollout(model.bind(topo1, weight), chart1, graph, steps=3, topology=topo1)
        torch.testing.assert_close(mixed.shares[-1][i:i+1], single.shares[-1], atol=2e-11, rtol=0.)
        objective = compute_hanoi_objective(chart1.to_native(mixed.shares[-1][i:i+1]), graph,
                                            lambda_fail=weight)["total"]
        objectives.append(objective.log().sum())
    grads = torch.autograd.grad(sum(objectives), tuple(model.parameters()))
    assert all(g.isfinite().all() for g in grads)
    assert sum(g.norm() for g in grads) > 0
    assert dict(zip(dict(model.named_parameters()), grads, strict=True))["edge_fault.0.weight"].norm() > 0
    for shares in mixed.shares:
        chart.require_feasible(shares, atol=1e-12)

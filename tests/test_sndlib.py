"""Standalone checks for archived OD data and sketched leverage."""

from dataclasses import replace
from pathlib import Path
import sys

import networkx as nx
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.neural_physarum import NeuralPhysarum
from src.physics import solve_kirchhoff, uniform_conductance
from src.sndlib import SNDLIB_BENCHMARK_NETWORKS, load_sndlib_network, load_sndlib_suite


def test_archive():
    suite = load_sndlib_suite()
    expected = ((12, 15, 132), (12, 18, 66), (15, 22, 210), (22, 36, 462),
                (25, 45, 300), (27, 51, 702), (35, 80, 595), (37, 57, 1332),
                (50, 88, 662), (54, 80, 1501), (65, 108, 1869), (161, 166, 14311))
    assert tuple(suite) == SNDLIB_BENCHMARK_NETWORKS
    for (name, (batch, meta)), (nodes, edges, demands) in zip(suite.items(), expected):
        assert (meta['num_nodes'], meta['num_edges'], meta['num_demands']) == (nodes, edges, demands), name
        assert batch.demands.shape == (1, nodes, demands)
        assert batch.lengths.shape == (1, edges)
        assert torch.isfinite(batch.lengths).all() and (batch.lengths > 0).all()
        assert torch.count_nonzero(batch.demands.sum(dim=1)) == 0
        assert ((batch.demands > 0).sum(dim=1) == 1).all()
        assert ((batch.demands < 0).sum(dim=1) == 1).all()
        magnitude = batch.demands.amax(dim=1).double()
        torch.testing.assert_close(magnitude.square().mean(), magnitude.new_tensor(1.0), atol=1e-7, rtol=0)
        assert torch.equal(batch.budget, batch.lengths.sum(dim=1))
        assert torch.equal(uniform_conductance(batch.lengths, batch.budget, 0.75), torch.ones_like(batch.lengths))
        pairs = list(map(tuple, batch.edge_index[0].T.tolist()))
        assert pairs == sorted(set(pairs)) and all(source < target for source, target in pairs)
        graph = nx.Graph()
        graph.add_nodes_from(range(nodes))
        graph.add_edges_from(pairs)
        assert nx.is_connected(graph)
        bridges = sum(1 for _ in nx.bridges(graph))
        assert meta['candidate_bridges'] == bridges
        assert meta['candidate_connectivity_n1'] == 1 - bridges / edges
        assert meta['name'] == name and len(set(meta['node_ids'])) == nodes
        assert meta['raw_coords'].shape == (nodes, 2) and np.isfinite(meta['raw_coords']).all()
        assert np.isfinite(meta['raw_length_mean']) and meta['raw_length_mean'] > 0
        assert np.isfinite(meta['demand_skew_ratio']) and meta['demand_skew_ratio'] >= 1
    base, base_meta = suite['germany50']
    union, union_meta = load_sndlib_network('germany50', candidate_mode='real_plus_delaunay',
                                           demand_weighting='unit', dtype=torch.float64)
    assert union_meta['num_edges'] > base_meta['num_edges']
    assert set(map(tuple, base.edge_index[0].T.tolist())) < set(map(tuple, union.edge_index[0].T.tolist()))
    assert union.demands.dtype == torch.float64
    assert torch.equal(union.demands, base.demands.sign().double())
    print('[PASS] all 12 networks: counts, OD conservation, RMS and budget; Delaunay/unit mode')


def _solve(batch, conductance, **kwargs):
    return solve_kirchhoff(conductance, batch.lengths, batch.edge_index, batch.demands,
                           node_mask=batch.node_mask, edge_mask=batch.edge_mask,
                           compute_resistance=True, **kwargs)


def test_jl_resistance():
    for device in ('cpu', 'cuda') if torch.cuda.is_available() else ('cpu',):
        batch = load_sndlib_network('germany50', dtype=torch.float64)[0].to(device)
        conductance = torch.ones_like(batch.lengths)
        rng_state = torch.random.get_rng_state()
        cuda_state = torch.cuda.get_rng_state() if device == 'cuda' else None
        exact = _solve(batch, conductance)
        sketched = _solve(batch, conductance, resistance_mode='jl', jl_probes=64)
        assert torch.equal(rng_state, torch.random.get_rng_state())
        if cuda_state is not None:
            assert torch.equal(cuda_state, torch.cuda.get_rng_state())
        exact_res, jl_res = (result['effective_resistance64'].flatten() for result in (exact, sketched))
        corr = torch.corrcoef(torch.stack((exact_res, jl_res)))[0, 1].item()
        rel_err = ((jl_res - exact_res).abs() / exact_res).median().item()
        assert corr > 0.90 and rel_err < 0.25, (device, corr, rel_err)
        torch.testing.assert_close(sketched['flows'], exact['flows'], atol=1e-12, rtol=1e-12)

        mixed = batch.edge_index.clone()
        mixed[:, :, ::2] = mixed[:, :, ::2].flip(1)
        flipped = _solve(replace(batch, edge_index=mixed), conductance, resistance_mode='jl', jl_probes=64)
        sym_diff = (sketched['effective_resistance64'] - flipped['effective_resistance64']).abs().max().item()
        assert sym_diff == 0.0, (device, sym_diff)
        estimates = torch.stack([_solve(batch, conductance, resistance_mode='jl', jl_probes=64,
                                        jl_seed=seed)['effective_resistance64'].flatten() for seed in range(32)])
        assert not torch.equal(estimates[0], estimates[1])
        average_rel_err = ((estimates.mean(dim=0) - exact_res).abs() / exact_res).mean().item()
        assert average_rel_err < 0.05, (device, average_rel_err)

        padded = replace(batch, edge_index=torch.nn.functional.pad(batch.edge_index, (0, 1)),
                         lengths=torch.nn.functional.pad(batch.lengths, (0, 1), value=1),
                         edge_mask=torch.nn.functional.pad(batch.edge_mask, (0, 1), value=False))
        probe = torch.nn.functional.pad(conductance, (0, 1)).requires_grad_()
        resistance = _solve(padded, probe, resistance_mode='jl')['effective_resistance64']
        gradient, = torch.autograd.grad(resistance.sum(), probe)
        assert torch.isfinite(gradient).all()
        assert resistance[0, -1] == gradient[0, -1] == 0
        assert torch.count_nonzero(gradient[0, :-1]) > 0
        print(f'[PASS] germany50 {device}: corr={corr:.6f}, median rel err={rel_err:.6f}, '
              f'32-seed mean rel err={average_rel_err:.6f}, flip diff={sym_diff}')


def test_leverage_rollout():
    torch.manual_seed(0)
    for device in ('cpu', 'cuda') if torch.cuda.is_available() else ('cpu',):
        model = NeuralPhysarum(use_leverage=True).to(device).eval()
        for name in ('abilene', 'geant', 'germany50'):
            batch = load_sndlib_network(name)[0].to(device)
            for mode in ('exact', 'jl'):
                with torch.no_grad():
                    conductance, _ = model(batch, gamma=0.75, resistance_mode=mode)
                assert not conductance.requires_grad and conductance.grad_fn is None
                assert torch.isfinite(conductance).all() and (conductance > 0).all(), (name, mode)
                torch.testing.assert_close((conductance.pow(0.75) * batch.lengths).sum(dim=1), batch.budget)
                assert all(parameter.grad is None for parameter in model.parameters())
        print(f'[PASS] {device}: 15-step no-grad LevOnly rollout on abilene, geant, germany50 in both modes')


if __name__ == '__main__':
    torch.set_num_threads(1)
    test_archive()
    test_jl_resistance()
    test_leverage_rollout()
    print('ALL SNDLIB & JL RESISTANCE TESTS PASSED!')

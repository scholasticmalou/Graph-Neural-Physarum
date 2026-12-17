"""Parity and fail-closed gates for the fused FP64 CUDA material root."""

from dataclasses import replace
from importlib.util import find_spec
import unittest
from unittest.mock import patch

import torch

from src import genfp_rollout
from src.datasets import generate_delaunay_dataset
from src.genfp_history import MarginalHistoryResponse
from src.genfp_policy import terminal_objective
from src.hanoi_hydraulics import generate_synthetic_water_dataset
from src.material_cuda import cuda_material_mirror_step
from src.material_update import MaterialUpdateNumericsError, material_mirror_step
from src.transport_cuda import PreparedCudaLinearFeedback
from src.transport_feedback import HydraulicTransportFeedback, LinearTransportFeedback
from experiments.run_genfp import _initial
from test_material_update import make_chart, tensor


def gpu_chart(chart):
    return replace(chart, lengths=chart.lengths.cuda(), budget=chart.budget.cuda(), edge_mask=chart.edge_mask.cuda())


@unittest.skipUnless(torch.cuda.is_available() and find_spec("triton") is not None, "CUDA and Triton required")
class MaterialCudaTests(unittest.TestCase):
    def test_mixed_boxes_kinks_pads_and_extreme_finite_drive(self):
        chart = make_chart(
            [[0.10, 0.13, 0.03, 0.18], [0.20, 0.20, 0.0, 0.0], [0.40, 0.60, 0.0, 0.0],
             [0.20, 0.20, 0.0, 0.0], [0.10, 0.10, 0.10, 0.0]],
            cap_ratio=4.0,
            mask=tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0]]).bool(),
        )
        x = tensor([[0.29, 0.23, 0.09, 0.39], [0.2, 0.8, 0, 0], [0.4, 0.6, 0, 0], [0.2, 0.8, 0, 0],
                    [0.33, 0.33, 0.34, 0]])
        nan = float("nan")
        g = tensor([[4.0, -0.5, -2.0, 0.8], [0.0, 1.0, nan, nan], [9e4, -9e4, nan, nan],
                    [1e4, -1e4, nan, nan], [0.0, 0.4, 0.4, nan]])
        left = g.clone()
        left[4, 0] = 1.0  # This edge stays pinned at the directional kink.
        s = tensor([[1.7, 0.35, 1.2, 3.0], [1.7, 0.4, nan, nan], [1.0, 1.0, nan, nan],
                    [1.7, 0.4, nan, nan], [1.0, 0.8, 1.3, nan]])
        expected = material_mirror_step(chart, x, g, eta=0.6, response=s, left_share_benefit=left)
        result = cuda_material_mirror_step(
            gpu_chart(chart), x.cuda(), g.cuda(), eta=0.6, response=s.cuda(), left_share_benefit=left.cuda(),
        )
        torch.testing.assert_close(result.shares.cpu(), expected.shares, atol=2e-13, rtol=0)
        self.assertTrue(torch.equal(result.shares.cpu()[2], x[2]))
        self.assertEqual(result.shares[4, 0].item(), x[4, 0].item())
        self.assertLessEqual(result.budget_residual.abs().max().item(), 1e-13)
        self.assertEqual(result.box_violation.max().item(), 0.0)

    def test_malformed_inputs_and_brackets_fail_closed(self):
        chart = gpu_chart(make_chart([[0.2, 0.2, 0.0]], mask=tensor([[1, 1, 0]]).bool()))
        x, g = tensor([[0.5, 0.5, 0.0]]).cuda(), tensor([[1.0, 2.0, 0.0]]).cuda()
        for bad in (x * 0.9, tensor([[0.1, 0.9, 0.0]]).cuda(), tensor([[0.5, 0.5, 0.01]]).cuda()):
            with self.assertRaises(ValueError):
                cuda_material_mirror_step(chart, bad, g, eta=1.0)
        with self.assertRaises(ValueError):
            cuda_material_mirror_step(chart, x, g, eta=1.0, response=-torch.ones_like(x))
        with self.assertRaises(ValueError):
            cuda_material_mirror_step(chart, x, g, eta=1.0, left_share_benefit=0.5 * g)
        with self.assertRaises(ValueError):
            cuda_material_mirror_step(chart, x, g, eta=1.0, left_share_benefit=g * float("nan"))
        with self.assertRaises(MaterialUpdateNumericsError):
            cuda_material_mirror_step(chart, x, tensor([[-1e308, 1e308, 0.0]]).cuda(), eta=2.0)
        empty = gpu_chart(make_chart([[0.5, 0.5000000000005]]))
        with self.assertRaisesRegex(ValueError, "empty"):
            cuda_material_mirror_step(empty, tensor([[0.5, 0.5]]).cuda(), tensor([[1.0, 0.0]]).cuda(), eta=1.0)

    def test_multiple_warps_match_reference_with_uneven_padding(self):
        rng = torch.Generator().manual_seed(81)
        mask = torch.rand((8, 257), generator=rng) > 0.2
        base = torch.rand(mask.shape, generator=rng, dtype=torch.float64) + 0.4
        x = torch.where(mask, base, 0.0)
        x = x / x.sum(-1, keepdim=True)
        chart = make_chart((0.4 * x).tolist(), cap_ratio=5.0, mask=mask)
        g = torch.randn(mask.shape, generator=rng, dtype=torch.float64)
        s = 0.2 + 4.8 * torch.rand(mask.shape, generator=rng, dtype=torch.float64)
        left = g + 0.3 * (torch.rand(mask.shape, generator=rng) > 0.5)
        for eta in (1e-320, 0.3, 2.0):
            prior = material_mirror_step(chart, x, g, eta=eta, response=s, left_share_benefit=left)
            fast = cuda_material_mirror_step(
                gpu_chart(chart), x.cuda(), g.cuda(), eta=eta, response=s.cuda(), left_share_benefit=left.cuda(),
            )
            torch.testing.assert_close(prior.shares, fast.shares.cpu(), atol=2e-13, rtol=1e-10)
            self.assertEqual(fast.box_violation.max().item(), 0.0)
            self.assertLessEqual(fast.budget_residual.abs().max().item(), 1e-13)

    def test_rollout_and_gradients_match_eager_in_both_domains(self):
        for domain, steps in (("linear", 15), ("water", 3)):
            with self.subTest(domain=domain):
                if domain == "linear":
                    batch = generate_delaunay_dataset(1, 21, 21, num_scenarios=16, seed=51, dtype=torch.float64).to("cuda")
                    adapter = LinearTransportFeedback()
                else:
                    batch = generate_synthetic_water_dataset(1, 16, 16, seed=1101, dtype=torch.float64).to("cuda")
                    adapter = HydraulicTransportFeedback()
                x = _initial(adapter, batch)
                model = MarginalHistoryResponse().double()
                torch.manual_seed(42)
                with torch.no_grad():
                    model.net[-1].weight.normal_(std=0.05)
                    model.history_weight.normal_(std=0.05)
                model.cuda()

                def run(fused):
                    model.zero_grad(set_to_none=True)
                    actual, op = [], cuda_material_mirror_step if fused else material_mirror_step
                    chosen = PreparedCudaLinearFeedback(batch=batch) if fused and domain == "linear" else adapter

                    def record(*args, **kwargs):
                        result = op(*args, **kwargs)
                        actual.append(result.shares)
                        return result

                    with patch.object(genfp_rollout, "material_mirror_step", record):
                        result = genfp_rollout.run_genfp(chosen, batch, x, steps=steps, response_policy=model.bind_rollout())
                    terminal_objective(result.last).sum().backward()
                    return actual, result, [p.grad.detach().clone() for p in model.parameters()]

                expected, prior, grads = run(False)
                actual, result, fused_grads = run(True)
                self.assertEqual(len(result.trace), steps)
                self.assertEqual([(r.status, r.trials, r.failures) for r in prior.trace],
                                 [(r.status, r.trials, r.failures) for r in result.trace])
                for y, y0 in zip(actual, expected, strict=True):
                    torch.testing.assert_close(y, y0, atol=3e-11, rtol=2e-9)
                torch.testing.assert_close(result.last.feedback.objective, prior.last.feedback.objective, atol=1e-9, rtol=1e-9)
                for g, g0 in zip(fused_grads, grads, strict=True):
                    torch.testing.assert_close(g, g0, atol=1e-7, rtol=1e-6)

    def test_prepared_chart_rejects_stale_graph_and_bad_physical_inputs(self):
        batch = generate_delaunay_dataset(1, 21, 21, num_scenarios=16, seed=51, dtype=torch.float64).to("cuda")
        adapter = PreparedCudaLinearFeedback(batch=batch)
        chart = adapter.coordinates(batch)
        x = _initial(adapter, batch)
        with self.assertRaises(ValueError):
            chart.require_feasible(x * 0.98)
        with self.assertRaises(ValueError):
            chart.to_native(x * float("nan"))
        with self.assertRaises(ValueError):
            chart.to_unit_benefit(chart.to_native(x), x * float("nan"))
        with self.assertRaisesRegex(ValueError, "rebuilt"):
            adapter.coordinates(replace(batch))
        batch.budget.add_(1.0)
        with self.assertRaisesRegex(ValueError, "rebuilt"):
            adapter.evaluate_for_update(x, batch, material_atol=1e-10)

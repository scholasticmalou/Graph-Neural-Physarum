"""Counterexamples and training checks for the one-step edge history."""

from types import SimpleNamespace
import unittest

import torch

from src.datasets import generate_delaunay_dataset
from src.genfp_history import MarginalHistoryResponse
from src.genfp_policy import EdgeResponse, _observations, terminal_objective
from src.genfp_rollout import Backtracking, run_genfp
from src.physics import uniform_conductance
from src.transport_feedback import LinearTransportFeedback
from test_material_update import make_chart, tensor
from test_transport_feedback import linear_path


class GenFPHistoryTests(unittest.TestCase):
    def test_same_seed_preserves_base_initialization_and_rng(self):
        torch.manual_seed(246)
        base = EdgeResponse()
        rng_after_base = torch.random.get_rng_state()
        torch.manual_seed(246)
        history = MarginalHistoryResponse()
        self.assertTrue(torch.equal(rng_after_base, torch.random.get_rng_state()))
        for name, value in base.state_dict().items():
            torch.testing.assert_close(history.state_dict()[name], value, rtol=0, atol=0)
        self.assertEqual(history.history_weight.count_nonzero().item(), 0)

    def test_change_is_signed_masked_and_reset_between_rollouts(self):
        chart = make_chart([[0.05, 0.05, 0.05, 0.0]], mask=torch.tensor([[True, True, True, False]]))
        x = tensor([[0.2, 0.3, 0.5, 0.0]])
        early = SimpleNamespace(share_benefit=tensor([[3.0, 1.0, -1.0, float("nan")]]), left_share_benefit=None)
        late = SimpleNamespace(share_benefit=tensor([[1.0, 3.0, -1.0, float("nan")]]), left_share_benefit=None)
        model = MarginalHistoryResponse().double()
        with torch.no_grad():
            model.net[-1].weight.fill_(0.1)
            model.history_weight.fill_(0.3)
        with self.assertRaisesRegex(RuntimeError, "fresh rollout"):
            model(chart, x, early)
        active = model.bind_rollout()
        active(chart, x, early)
        changed = active(chart, x, late)
        standalone = model.bind_rollout()(chart, x, late)
        self.assertEqual(changed[~chart.edge_mask].item(), 1.0)
        self.assertGreater((changed - standalone).abs().max().item(), 1e-3)
        constant = model.bind_rollout()
        constant(chart, x, late)
        torch.testing.assert_close(constant(chart, x, late), standalone, rtol=0, atol=0)

    def test_rejected_physics_probes_do_not_enter_the_history(self):
        class Observer(MarginalHistoryResponse):
            def _respond(self, shares, mask, obs, delta):
                seen_delta.append(delta)
                return super()._respond(shares, mask, obs, delta)

        class Recorder:
            def coordinates(self, batch):
                return adapter.coordinates(batch)

            def evaluate_for_update(self, *args, **kwargs):
                entry = adapter.evaluate_for_update(*args, **kwargs)
                feedback.append(entry)
                return entry

        graph = linear_path(3)
        adapter = LinearTransportFeedback(gamma=1.0, lambda_fail=0.0)
        start = tensor([[0.25, 0.75]])
        seen_delta, feedback = [], []
        chart = adapter.coordinates(graph)
        policy = Observer().double()
        result = run_genfp(
            Recorder(), graph, start, steps=2, response_policy=policy.bind_rollout(),
            backtracking=Backtracking(initial_scale=20.0),
        )
        self.assertEqual(result.trace[0].status, "accepted")
        self.assertGreater(result.trace[0].trials, 1)
        self.assertEqual(len(seen_delta), 2)
        self.assertIsNone(seen_delta[0])
        accepted = feedback[result.trace[0].trials]
        candidate = chart.to_shares(accepted.native_design)
        expected = _observations(chart, candidate, accepted)[..., 2] - _observations(chart, start, feedback[0])[..., 2]
        torch.testing.assert_close(seen_delta[1], expected)

    def test_same_initial_rollout_and_history_weight_learns(self):
        graph = generate_delaunay_dataset(1, 9, 9, seed=51, dtype=torch.float64)
        adapter = LinearTransportFeedback()
        chart = adapter.coordinates(graph)
        native = uniform_conductance(graph.lengths, graph.budget, adapter.gamma, edge_mask=graph.edge_mask)
        x = chart.to_shares(native)
        model = MarginalHistoryResponse().double()
        base = EdgeResponse().double()
        base.net.load_state_dict(model.net.state_dict())
        old = run_genfp(adapter, graph, x, steps=3, response_policy=base)
        new = run_genfp(adapter, graph, x, steps=3, response_policy=model.bind_rollout())
        self.assertEqual(old.trace, new.trace)
        self.assertTrue(torch.equal(old.last.shares, new.last.shares))
        trainer = torch.optim.Adam(model.parameters(), lr=0.003)
        terminal_objective(new.last).mean().backward()
        trainer.step()
        trainer.zero_grad(set_to_none=True)
        trained = run_genfp(adapter, graph, x, steps=3, response_policy=model.bind_rollout())
        terminal_objective(trained.last).mean().backward()
        grad = model.history_weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().max().item(), 1e-9)

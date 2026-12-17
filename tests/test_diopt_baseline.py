import json
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.baselines import diopt_upstream as upstream
from experiments.baselines.diopt_author import AuthorTransport, author_eval_score
from experiments.baselines.diopt_problem import Capacity, OutsideCapacity, Score, TransportProblem
from experiments.baselines.run_diopt import SCHEMA, Training, freeze_inputs, load_split, read_labels
from src.datasets import generate_delaunay_dataset
from src.hanoi_hydraulics import generate_synthetic_water_dataset
from src.transport_feedback import HydraulicTransportFeedback, LinearTransportFeedback


class DiOptTaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cap = Capacity(32, 96, 3)
        cls.wg = generate_synthetic_water_dataset(1, 16, 16, seed=1101, num_scenarios=2, dtype=torch.float64)
        cls.lg = generate_delaunay_dataset(1, 18, 18, seed=1001, regime="multicommodity_fullcover",
                                          num_scenarios=16, dtype=torch.float64)

    def test_completion_and_supervised_label_round_trip(self):
        for g, a in [(self.wg, HydraulicTransportFeedback()), (self.lg, LinearTransportFeedback())]:
            p = TransportProblem(g, a, self.cap)
            for x in (p.base, p.decode(torch.zeros(self.cap.edges-1, dtype=torch.float64))):
                torch.testing.assert_close(p.decode(p.encode(x)), x, rtol=2e-14, atol=1e-14)
            action = torch.linspace(-1, 1, self.cap.edges-1, dtype=torch.float64)
            x = p.decode(action)
            self.assertAlmostEqual(x.sum().item(), 1., places=13)
            action[p.m-1:] = 0.87
            torch.testing.assert_close(p.decode(action), x, rtol=0, atol=0)

    def test_objectives_match_main_evaluator_at_two_designs(self):
        for g, a in [(self.wg, HydraulicTransportFeedback()), (self.lg, LinearTransportFeedback())]:
            p = TransportProblem(g, a, self.cap)
            for scale in (0., .003):
                x = p.decode(torch.linspace(-scale, scale, self.cap.edges-1, dtype=torch.float64))
                native_x = p.lo.new_zeros(g.edge_mask.shape)
                native_x[0, p.edge_indices] = x
                direct = a.evaluate_for_update(native_x, g, material_atol=1e-10)
                s = p.score(x)
                self.assertIsNone(s.failure)
                self.assertTrue(np.isclose(s.objective, direct.objective.item(), rtol=1e-9, atol=1e-9))
                if p.water:
                    self.assertAlmostEqual(s.deficit_m, direct.scores["nom_max_deficit"].item(), places=8)

    def test_box_violations_and_solver_failures_are_distinct(self):
        p = TransportProblem(self.wg, HydraulicTransportFeedback(), self.cap)
        x = p.base.clone()
        delta = x[0] - p.lo[0]/2
        x[0] -= delta
        x[1] += delta
        s = p.score(x)
        self.assertFalse(s.feasible)
        self.assertGreater(s.material_violation, 1e-6)
        self.assertIsNotNone(s.objective)
        from unittest.mock import patch
        from src.hanoi_hydraulics import HydraulicConvergenceError
        with patch.object(p, "physical", side_effect=HydraulicConvergenceError("test")):
            failed = p.score(x)
        self.assertEqual(failed.failure, "HydraulicConvergenceError")
        self.assertIsNone(failed.objective)
        self.assertLess(s.rank(), failed.rank())

    def test_linear_load_moment_preserves_all_quadratic_objectives(self):
        a = LinearTransportFeedback()
        p = TransportProblem(self.lg, a, self.cap)
        repeated = replace(self.lg, demands=self.lg.demands.repeat(1, 1, 2).flip(-1))
        q = TransportProblem(repeated, a, self.cap)
        torch.testing.assert_close(p.condition, q.condition)
        self.assertAlmostEqual(p.score(p.base).objective, q.score(q.base).objective, places=10)

    def test_fixed_dimensions_and_absent_label_features(self):
        p = TransportProblem(self.wg, HydraulicTransportFeedback(), self.cap)
        changed = replace(self.wg, d_ref=self.wg.lengths*999)
        q = TransportProblem(changed, HydraulicTransportFeedback(), self.cap)
        torch.testing.assert_close(p.condition, q.condition)
        with self.assertRaises(OutsideCapacity):
            TransportProblem(self.wg, HydraulicTransportFeedback(), Capacity(32, 3, 3))
        with self.assertRaises(OutsideCapacity):
            TransportProblem(self.wg, HydraulicTransportFeedback(), Capacity(32, 96, 1))

    def test_inference_ordering_with_large_physical_objectives(self):
        a = Score(2., 0, 0, 0, 0, True)
        b = Score(1., 0, 0, 0, 0, True)
        c = Score(.2, 1, 0, 1, 0, False)
        bad = Score(None, None, 0, 0, 0, False, "failed")
        self.assertEqual(sorted(range(4), key=lambda i: [a,b,c,bad][i].rank()), [1,0,2,3])
        self.assertEqual(sorted(range(4), key=lambda i: -author_eval_score([a,b,c,bad][i])), [1,0,2,3])
        self.assertGreater(author_eval_score(replace(a, objective=150000.)),
                           author_eval_score(replace(a, objective=250000.)))

    @unittest.skipUnless((upstream.CACHE/"diffopt.py").exists(), "run the DiOpt fetch command")
    def test_actual_author_sampler_weight_and_buffer_update(self):
        torch.manual_seed(55)
        p = TransportProblem(self.lg, LinearTransportFeedback(), self.cap)
        x = p.base
        initial = p.score(x)
        saved_type = torch.get_default_dtype()
        self.addCleanup(torch.set_default_dtype, saved_type)
        t = AuthorTransport([p], {p.graph_sha256:(p.encode(x), initial)},
                            Training(timesteps=2, train_samples=2), torch.device("cpu"))
        trainer = t.trainer
        self.assertEqual(type(trainer).__module__, "diffopt")
        # Two draws plus the stored design; all material-feasible at this small amplitude.
        draws = torch.zeros(2, self.cap.edges-1, dtype=torch.float64)
        draws[0,0], draws[1,1] = .002, -.004
        scores = [p.score(s) for s in p.decode(torch.cat((draws, t.labels)))]
        raw = torch.tensor([.1*np.exp(min(2, initial.objective-s.objective)) for s in scores])
        self.assertTrue(all(s.feasible for s in scores))
        idx = torch.tensor([0])
        with patch.object(trainer.actor, "p_sample_loop", return_value=draws), \
                patch.object(trainer.actor, "loss", wraps=trainer.actor.loss) as loss:
            t.bootstrap_step(idx)
            self.assertEqual(trainer.step, 1)
            self.assertAlmostEqual(loss.call_args.kwargs["weights"].item(), (raw.max()-raw.mean()).item(), places=12)
            torch.testing.assert_close(loss.call_args.args[0][0], torch.cat((draws,t.labels))[raw.argmax()])
            self.assertEqual(t.calls, 4)
            t.bootstrap_step(idx)
            self.assertEqual(trainer.step, 2)
            self.assertEqual(loss.call_args.kwargs["weights"].item(), 0.)
            self.assertEqual(t.calls, 8)

    def test_labels_require_exact_train_set_and_verified_objective(self):
        p = TransportProblem(self.lg, LinearTransportFeedback(), self.cap)
        row = dict(graph_sha256=p.graph_sha256, shares=p.base.tolist(), score=asdict(p.score(p.base)))
        data = dict(schema=SCHEMA, domain="linear", linear_task="suite_a_fullcover", smoke=True, split="train", rows=[row])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"labels.json"
            for split, digest, discrepancy in (("train", p.graph_sha256, 1), ("id", p.graph_sha256, 0),
                                              ("train", "tampered", 0)):
                altered = dict(data, split=split, rows=[dict(row, graph_sha256=digest, score={
                    **row["score"], "objective": row["score"]["objective"]+discrepancy})])
                path.write_text(json.dumps(altered), encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_labels(path, "linear", "suite_a_fullcover", True, [p])

    def test_upstream_integrity_rejects_modified_file(self):
        with self.assertRaisesRegex(ValueError, "blob mismatch"):
            upstream.verify("diffusion.py", b"pass")

    def test_exact_input_roundtrip_and_tamper_detection(self):
        cpu = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"inputs.pt"
            args = SimpleNamespace(domain="water", linear_task="suite_a_fullcover", smoke=True, out=path)
            freeze_inputs(args, cpu)
            _, train = load_split("water", args.linear_task, "train", True, cpu, path)
            _, valid = load_split("water", args.linear_task, "validation", True, cpu, path)
            self.assertEqual((len(train), len(valid)), (2,1))
            changed = torch.load(path, weights_only=True)
            changed["splits"]["train"]["graphs"][0]["budget"].add_(1)
            torch.save(changed, path)
            with self.assertRaisesRegex(ValueError, "fingerprints"):
                load_split("water", args.linear_task, "train", True, cpu, path)


if __name__ == "__main__":
    unittest.main()

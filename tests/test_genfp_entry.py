"""Validate dispatcher routing, frozen checkpoints, and split protocol gates."""

import argparse
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import torch

from src.determinism import model_weights_sha256
from src.genfp_policy import EdgeResponse
from src.transport_feedback import HydraulicTransportFeedback, LinearTransportFeedback


ROOT = Path(__file__).resolve().parents[1]


class GenFPEntryTests(unittest.TestCase):
    def test_linear_main_task_specs_match_the_frozen_archive(self):
        import json
        runner = runpy.run_path(str(ROOT / "experiments" / "run_genfp.py"))
        archive = ROOT / "outputs" / "phase2_3_unified" / "phase2_3_unified_results.json"
        if not archive.exists():
            self.skipTest("Historical synthetic results needed to check exact protocol")
        expected = json.loads(archive.read_text(encoding="utf-8"))["synthetic"]
        keys = {"id": "ID_N20", "ood50": "OOD_N50", "ood100": "OOD_N100"}
        for task, (_, gamma, weight) in runner["LINEAR_TASKS"].items():
            splits = runner["_split_specs"]("linear", False, task)
            self.assertEqual({keys[key] for key in splits if key in keys}, set(expected[task]))
            for key, spec in splits.items():
                if key in keys:
                    historical = expected[task][keys[key]]
                    self.assertEqual(spec, historical["spec"])
                    self.assertEqual((gamma, weight), (historical["gamma"], historical["lambda_fail"]))
        networks = ROOT / "outputs" / "phase2_5_expansion" / "sndlib26_results.json"
        if networks.exists():
            expected_networks = json.loads(networks.read_text(encoding="utf-8"))["networks"]
            self.assertEqual(tuple(expected_networks), runner["SNDLIB_MAIN_CASES"])

    def test_all_default_entries_and_legacy_aliases(self):
        for experiment in ("linear-synthetic", "water-synthetic-hanoi", "sndlib-transfer", "ieee-transfer", "tokyo-transfer", "water-real"):
            for old in (False, True):
                key = "legacy-" + experiment if old else experiment
                output = subprocess.check_output(
                    [sys.executable, "experiments/run.py", "show", key], cwd=ROOT, text=True,
                )
                self.assertIn("python scripts/" if old else "python experiments/run_genfp.py", output)
        for override in ("--out-dir", "--domain", "--suite"):
            result = subprocess.run(
                [sys.executable, "experiments/run.py", "run", "linear-synthetic", "--name", "invalid",
                 "--dry-run", "--", override, "wrong"], cwd=ROOT, capture_output=True, text=True,
            )
            self.assertNotEqual(result.returncode, 0)

    def test_frozen_weights_bind_domain_steps_source_and_contents(self):
        runner = runpy.run_path(str(ROOT / "experiments" / "run_genfp.py"))
        args = argparse.Namespace(domain="linear", steps=15, smoke=True)
        source = runner["_source_hashes"]()
        linear = runner["_protocol"](args, LinearTransportFeedback())
        water = runner["_protocol"](argparse.Namespace(domain="water", steps=15, smoke=True), HydraulicTransportFeedback())
        for protocol in (linear, water):
            specs = protocol["synthetic_splits"]
            self.assertEqual(len(specs), len({spec["seed"] for spec in specs.values()}))
            self.assertGreater(min(s["n_min"] for k, s in specs.items() if k.startswith("ood")), specs["train"]["n_max"])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixed.pt"
            model = EdgeResponse().double()
            bundle = {"schema": runner["SCHEMA"], "protocol": linear, "source_sha256": source,
                      "state_dict": model.state_dict(), "weight_sha256": model_weights_sha256(model)}
            torch.save(bundle, path)
            load = runner["_checkpoint_model"]
            replay, _ = load(path, linear, source, "cpu")
            self.assertEqual(model_weights_sha256(model), model_weights_sha256(replay))
            for wrong, msg in ((water, "protocol"), ({**linear, "steps": 3}, "protocol"), ({**linear, "smoke": False}, "protocol")):
                with self.assertRaisesRegex(ValueError, msg):
                    load(path, wrong, source, "cpu")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load(path, linear, {"old": "source"}, "cpu")
            torch.save({**bundle, "weight_sha256": "wrong"}, path)
            with self.assertRaisesRegex(ValueError, "mismatched weights"):
                load(path, linear, source, "cpu")

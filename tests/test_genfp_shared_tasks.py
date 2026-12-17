"""U15 input contract: no training, policy loading or real data."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from experiments.baselines import shared_tasks as tasks


BUNDLE = tasks.ROOT / "archive/genfp_shared_tasks_20261216"
PUBLIC = BUNDLE / "public/tasks.pt"


class PublicInputs(unittest.TestCase):
    def test_input_view_does_not_serialize_hidden_rows(self):
        tensor = torch.arange(15).reshape(5, 3)
        view = tasks.clean(tensor[:1])
        self.assertEqual(view.untyped_storage().nbytes(), view.nbytes)
        tensor.zero_()
        self.assertEqual(view.tolist(), [[0, 1, 2]])

    def test_reject_modified_source(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "index.json"
            path.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                tasks.verified(path, tasks.INPUTS)


@unittest.skipUnless(PUBLIC.exists() and tasks.U11.exists(), "U15 and U11 archives required")
class DevelopmentBundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        n = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, n)
        torch.set_num_threads(1)
        cls.rows = list(tasks.inspect(PUBLIC))

    def test_consistency(self):
        manifest = json.loads((BUNDLE / "manifest.json").read_bytes())
        self.assertEqual(manifest["split"], "development_only")
        tasks.verified(PUBLIC, manifest["public"])
        table = tasks.verified(BUNDLE / "cases.csv", manifest["cases"])
        with table.open(encoding="utf8") as f:
            self.assertEqual(list(csv.DictReader(f)),
                             [{k: str(v) for k, v in r.items()} for r in self.rows])
        tasks.check_groups(self.rows)
        self.assertEqual(len({r["case"] for r in self.rows}), 1671)
        self.assertEqual(len({r["graph"] for r in self.rows}), 376)
        self.assertEqual(sum(r["objects"] == 0 for r in self.rows), 448)
        water = [r for r in self.rows if r["kind"] == "water" and not r["feasible0"]]
        self.assertEqual((len(water), len({r["graph"] for r in water})), (6, 4))
        sizes = {r["nodes"] for r in self.rows if r["case"].startswith("micro_id_24_small/")}
        self.assertEqual((min(sizes), max(sizes)), (18, 26))

    def test_reject_broken_pairs_even_if_count_is_unchanged(self):
        for name, change in (("M-N", dict(graph="other")),
                             ("L-function-guard", dict(weight=.123)),
                             ("M-event", dict(recovery=0))):
            rows = [r.copy() for r in self.rows]
            next(r for r in rows if r["task"] == name).update(change)
            with self.assertRaises(ValueError):
                tasks.check_groups(rows)

    def test_reject_answer_or_modified_start(self):
        data = torch.load(PUBLIC, weights_only=True, map_location="cpu")
        sample = next(iter(next(iter(data.values()))["blocks"].values()))
        with TemporaryDirectory() as d:
            path = Path(d) / "broken.pt"
            sample["truth"] = {}
            torch.save(data, path)
            with self.assertRaisesRegex(ValueError, "Unexpected public fields"):
                next(tasks.inspect(path))
            del sample["truth"]
            sample["initial"][0, 0] += 1.
            torch.save(data, path)
            with self.assertRaises(ValueError):
                next(tasks.inspect(path))

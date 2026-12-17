"""Do not allow a local pilot, a different problem or a solver component to claim a paper row."""
import unittest

from experiments.baselines.release_external import ROOT,digest,read,rows,select_external


class ReleaseTest(unittest.TestCase):
    def test_exclusions(self):
        for label in ("short_run_only","interface_only","published_only","internal",
                      "posthoc_repair","scale_diagnostic"):
            self.assertEqual(list(select_external([dict(evidence=label)])),[])
        self.assertEqual(list(select_external([dict(role="internal",evidence="measured")])),[])

    def test_layer_not_a_model(self):
        result,=select_external([dict(domain="wireless",evidence="solver_replay",method="split",role="diagnostic")])
        self.assertEqual(result["category"],"author_layer")
        self.assertNotEqual(result["method"],"PiNet")


@unittest.skipUnless((ROOT/"release.json").exists(),"requires lab archives")
class ExternalEvidenceTest(unittest.TestCase):
    def test_release_integrity(self):
        book=read(ROOT/"release.json")
        for f,pin in book["inputs"].items():
            self.assertEqual(digest(f),pin)
        for f,pin in book["files"].items():
            self.assertEqual(digest(ROOT/f),pin)
        self.assertIsNone(book["strict_original_wireless_delivery"])

    def test_native_and_replayed_do_not_mix(self):
        source=list(rows(ROOT/"native_reports.csv"))
        self.assertEqual(len(source),25)
        self.assertTrue(all(r["source"].startswith("https://") and r["scope"]=="published_only" for r in source))
        self.assertEqual(len([r for r in source if r["method"] in ("GCN","GD-Net")]),14)
        for run in rows(ROOT/"project_panels.csv"):
            self.assertNotIn(run["method"],{"CDU","PiNet","FSNet","PDL","GD-Net","GCN"})
            self.assertNotIn(run["role"],{"internal","ablation"})
            self.assertFalse(run["reported_gap_pct"])

    def test_full_replay(self):
        data=list(rows(ROOT/"weights.csv"))
        self.assertEqual(len(set(r["run"] for r in data)),10)
        self.assertEqual(sum(int(r["n"]) for r in data),7594)
        self.assertEqual(sum(int(r["points"]) for r in data),42488)
        self.assertTrue(all(int(r["nonidentical"])==0 for r in data))
        self.assertEqual(len(list(rows(ROOT/"bm.csv"))),81)
        self.assertEqual(read(ROOT/"wmmse.json")["graphs"],512)

    def test_only_one_probe_per_protocol_and_seed(self):
        data=list(rows(ROOT/"pinet_layer.csv"))
        counts={(int(r["iterations"]),int(r["seed"])):int(r["delivered"]) for r in data}
        self.assertEqual(counts,{(100,0):3,(100,1):2,(400,0):11,(400,1):10})
        self.assertTrue(all(int(r["changed"])==0 for r in data))

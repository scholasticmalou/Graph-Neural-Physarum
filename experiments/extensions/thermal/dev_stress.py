"""Independent T1-D only: double all three sources on the frozen dev records."""
import csv
from dataclasses import replace
from pathlib import Path

from panel import ROOT, generate, sha, encode, dev_case, torch

if __name__ == "__main__":
    torch.set_num_threads(1)
    panel = ROOT/"output"
    manifest = panel/"input_manifest.csv"
    assert sha(manifest.read_bytes()) == "5c369dc70f1b256c81721e2bc6ffe5ccc8c9886cb9322681eae14a308648811a"
    with manifest.open() as fp:
        dev = [row for row in csv.DictReader(fp) if row["split"] == "dev"]
    dest = ROOT/"stress"
    dest.mkdir(exist_ok=False)
    rows = []
    for row in dev:
        wl, _, inputs, net = next(t for t in generate(int(row["seed"]), int(row["n"]))
                                  if t[1] == row["condition_id"])
        assert wl == row["wl"] and sha(encode(inputs)) == row["sha256"]
        trial = replace(net, heat=tuple(2*q for q in net.heat))
        rows.append(dev_case(row, trial))
    assert len(rows) == 96 and len(set(row["graph_id"] for row in rows)) == 24
    path = dest/"dev72.csv"
    with path.open("x", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)
    files = [Path(__file__), Path(__file__).with_name("panel.py"), panel/"complete.json",
             ROOT/"GENFP_THERMAL_DEV_STRESS_2026-12-16.md", path]
    (dest/"complete.json").write_bytes(encode({p.name: sha(p.read_bytes()) for p in files}))
    print("PASS", len(rows), sha(path.read_bytes()))

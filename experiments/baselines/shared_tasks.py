"""Export U13 development inputs without the per-seed design trajectories.

Only the public/ directory belongs on the solver side. The adjacent case table
is for the scorer: join the three-part case ID, cluster by graph, never by seed.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.unification.replay_release import INPUTS, case
from src.determinism import sha256_file

U11 = ROOT / "archive/genfp_budget_20261216/raw"
U11_INDEX = "afa1269ae7ba9c93fb725f73715ea4f1457b0ffb56da47608bef40cd78507b2e"
LINEAR = ("chart", "topology", "fixed_values", "loads", "service", "nodal", "weight")
FIELDS = {"elec": LINEAR, "paired": LINEAR, "water": ("batch", "chart"),
          "heat": ("network",), "micro": ("batch", "occlusion")}
EXPECTED = {"elec": 128, "paired": 640, "water": 64, "heat": 192, "micro": 647}


def verified(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(f"Source digest mismatch: {path.name}")
    return path


def clean(x):
    # A view can serialize its entire backing storage, including unselected rows.
    if isinstance(x, torch.Tensor):
        return x.detach().clone(memory_format=torch.contiguous_format)
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, tuple):
        return tuple(clean(v) for v in x)
    if x is None or isinstance(x, (bool, int, float)):
        return x
    raise TypeError(f"Unexpected field type: {type(x)}")


def extract(inputs):
    files = json.loads(verified(inputs / "index.json", INPUTS).read_bytes())["files"]
    jobs = {}
    for name, digest in sorted(files.items()):
        path = verified(inputs / (name + ".pt"), digest)
        raw = torch.load(path, map_location="cpu", weights_only=True)
        kind = raw["kind"]
        if name != raw["name"] or not name.startswith(kind):
            raise ValueError(f"Wrong input packet: {name}")
        blocks = {}
        for block, src in sorted(raw["blocks"].items()):
            v = {k: clean(src["inputs"][k]) for k in FIELDS[kind]}
            if kind == "water":
                v["batch"]["d_ref"] = None
            blocks[block] = {"inputs": v, "initial": clean(src["initial"])}
        jobs[name] = {"kind": kind, "blocks": blocks}
    return jobs


def task_id(kind, block, service, label):
    if kind == "paired":
        suffix = "guard" if service else "plain"
        return f"L-function-{suffix}"
    if kind == "micro":
        return "M-" + ("M" if block.startswith("M_") else block.split("_")[-1])
    if kind == "water":
        return {"head100": "W-equal", "head85": "W-unequal"}[label]
    return {"elec": "L-power", "heat": "T-radiation"}[kind]


def inspect(public):
    files = json.loads(verified(U11 / "complete.json", U11_INDEX).read_bytes())["files"]
    jobs = torch.load(public, weights_only=True, map_location="cpu")
    if jobs.keys() != files.keys():
        raise ValueError("Incomplete set of source packets")
    for name, job in jobs.items():
        spec = json.loads(verified(U11 / (name + ".json"), files[name]).read_bytes())
        kind = job["kind"]
        if kind != spec["family"] or job["blocks"].keys() != spec["blocks"].keys():
            raise ValueError(f"Packet layout mismatch: {name}")
        with np.load(verified(U11 / (name + ".npz"), spec["data"])) as ref:
            for block, sample in job["blocks"].items():
                if set(sample) != {"initial", "inputs"} or set(sample["inputs"]) != set(FIELDS[kind]):
                    raise ValueError(f"Unexpected public fields: {name}/{block}")
                adapter, task = case(kind, block, sample)
                x = adapter.initial
                adapter.chart.require_feasible(x)
                obs = adapter.observe(x, reference=False)
                cost, margin, _ = task.score(obs, obs)
                objects = obs.equilibrium.service.mask.sum(1)
                # The scorer checks only pre-decision values; never export reference outcomes.
                key = f"{block}/MD/"
                np.testing.assert_array_equal(x.numpy(), ref[key + "x"][0])
                np.testing.assert_allclose(cost.numpy(), ref[key + "j"][0], rtol=1e-9, atol=1e-10)
                np.testing.assert_array_equal((margin >= 0).numpy(), ref[key + "ok"][0])
                meta = spec["blocks"][block]
                if len(meta["keys"]) != len(x):
                    raise ValueError(f"Missing case keys: {name}/{block}")
                for i, graph in enumerate(meta["keys"]):
                    w = "" if task.power_weight is None else float(task.power_weight[i])
                    label = meta["label"]
                    name_id = task_id(kind, block, int(objects[i]), label)
                    # The archive's meta["n"] is the padded width for some micro batches.
                    yield dict(case=f"{name}/{block}/{i}", task=name_id, kind=kind,
                               graph=f"{kind}:{graph}", label=label,
                               nodes=int(adapter.top.node_mask[i].sum()),
                               edges=int(adapter.top.edge_mask[i].sum()), weight=w,
                               objects=int(objects[i]), feasible0=int(margin[i] >= 0),
                               recovery=int(task.recovery))


def check_groups(rows):
    if Counter(r["kind"] for r in rows) != EXPECTED:
        raise ValueError("Incorrect development cohort")
    groups = {}
    for r in rows:
        groups.setdefault(r["task"], Counter())[r["graph"]] += 1
        if bool(r["recovery"]) != (r["task"] == "M-event"):
            raise ValueError(f"Incorrect recovery flag: {r['case']}")
    for left, right in (("M-D", "M-N"), ("W-equal", "W-unequal"),
                        ("L-function-plain", "L-function-guard")):
        if groups[left] != groups[right]:
            raise ValueError(f"Unpaired task groups: {left}, {right}")
    if groups["M-event"].keys() != groups["M-D"].keys():
        raise ValueError("Occlusions do not match the intact cohort")
    for name in ("L-function-guard", "L-function-plain"):
        actual = Counter((r["graph"], r["weight"]) for r in rows if r["task"] == name)
        expected = Counter((g, w) for g in groups[name] for w in (0., .25, .5, .75, 1.))
        if actual != expected:
            raise ValueError(f"Missing or duplicate objective pairs: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="private U13 inputs/ directory")
    parser.add_argument("output", type=Path, help="new output directory")
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as work:
        stage = Path(work) / "bundle"
        public = stage / "public/tasks.pt"
        public.parent.mkdir(parents=True)
        torch.save(extract(args.inputs), public)
        rows = list(inspect(public))
        check_groups(rows)
        table = stage / "cases.csv"
        with table.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        manifest = dict(split="development_only", inputs=INPUTS, metadata=U11_INDEX,
                        exporter=sha256_file(Path(__file__)), public=sha256_file(public),
                        cases=sha256_file(table), configs=len(rows),
                        groups=len({r["graph"] for r in rows}), torch=str(torch.__version__))
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        stage.rename(out)
    print(manifest)


if __name__ == "__main__":
    main()

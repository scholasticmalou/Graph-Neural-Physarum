"""Read-only E12 evaluation with the sealed P1d solver and its original B rule."""
import json
import sys
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
REF = Path("/mnt/data01/Zhangxuheng/bioai_secy_20261214_bOXpJc")
BASE = REF/"archive/sec_y_loop_20261214"
sys.path.insert(0, str(REF/"experiments/sec_y_loop"))
import locked as src
import loop
import gradients

read, sha = src.e.read, src.digest
MODES = ("plain", "sec")
PLAN = ROOT/"GENFP_PRESSURE_SCALE_2026-12-14.md"


def verify():
    src.setup()
    assert sha(BASE/"summary.json") == "5446ac3c115a2f7867c4bb35cc7bcff319cf26fdf71445dad01258848a04e8d8"
    for name, script in (("runs", loop), ("gradients", gradients)):
        f = BASE/(name+".json")
        assert sha(f) == read(BASE/"summary.json")["files"][f.name]
        assert src.lock(script.__file__) == read(f)["stamp"]
    seal = read(ROOT/"sealed.json")
    for filename, expected in seal["gate"]["hashes"].items():
        assert sha(Path(filename)) == expected
    for key, info in seal["runs"].items():
        assert info["initial"] == read(src.P/"sealed.json")["runs"][key]["initial"]
        assert sha(ROOT/key/"history.json") == info["history"]
        assert sha(ROOT/key/"e12.pt") == info["weights"]
        assert sha(PLAN) == info["protocol"]
    return {f.name:sha(f) for f in (Path(__file__), ROOT/"sealed.json", PLAN, BASE/"summary.json")}


def rollout(job):
    i, task, sd, arm = job
    path = ROOT/"runs"/f"{i}_{task}_{sd}_{arm}.npz"
    if path.exists():
        with np.load(path) as z:
            assert json.loads(str(z["stamp"])) == stamp
        return path.name
    header = src.P/"eval"/f"{i}.json"
    assert sha(header) == headers[str(i)]
    meta = read(header)
    assert sha(Path("prev/eval")/header.name) == src.c.INDEX["delivery"]["files"][str(i)]
    case = src.c.inputs(i)[task]
    assert list(src.topology_keys(case[1])) == meta["keys"]
    mode, rule = arm[:-1], arm[-1]
    key = mode+str(sd)
    model = models[key]
    packet, clock = loop.simulate(model, case, rule)
    assert src.params(model) == states[key]
    row, = [x for x in meta["rows"] if (x["task"],x["seed"],x["arm"]) == (task,sd,mode)]
    prior = header.parent/row["file"]
    assert sha(prior) == row["sha"]
    same_entry = BASE/"runs"/path.name
    assert sha(same_entry) == trace_hashes[path.name]
    with np.load(prior) as z, np.load(same_entry) as control:
        for field, old in (("room","start_room"), ("power","start_kw"), ("x","x")):
            ref = z[old][0] if old == "x" else z[old]
            if field == "power":  # P0 reassembles q times drop; P1d reads the solver output.
                np.testing.assert_allclose(packet[field][0],ref,rtol=1e-13,atol=1e-12)
            else:
                np.testing.assert_array_equal(packet[field][0],ref)
            np.testing.assert_array_equal(packet[field][0],control[field][0])
        assert np.array_equal(packet["target"], z["target"])
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **packet, stamp=json.dumps(stamp), ledger=json.dumps(clock),
                        w1=np.array([r["diss"] for r in row["w1"]]),
                        w1_ok=np.array([r["ok"] for r in row["w1"]]),
                        keys=meta["keys"], tag=meta["tag"], head=meta["head"], split=meta["split"])
    tmp.replace(path)
    return path.name


def run(group, workers):
    global stamp, models, states, headers, trace_hashes
    stamp = verify()
    dest = ROOT/group
    dest.mkdir(exist_ok=True)
    if group == "runs":
        trace_hashes = read(BASE/"runs.json")["files"]
        headers = read(src.P/"evaluated.json")["files"]
        states = {k:r["state"] for k,r in read(ROOT/"sealed.json")["runs"].items()}
        models = {k:src.load(k, ROOT) for k in states}
        jobs = []
        for i in range(100):
            tasks = sorted({r["task"] for r in read(src.P/"eval"/f"{i}.json")["rows"]})
            jobs.extend(product([i], tasks, [0,1], ["plain0","plainB","sec0","secB"]))
        assert len(jobs) == 1200
        work = rollout
    else:
        assert group == "grads"
        # "p0" is the archived helper's selector for the passed-in final checkpoint.
        gradients.DIR, gradients.P, gradients.stamp = dest, ROOT, stamp
        gradients.blocks = src.a.blocks("train")
        gradients.normals = src.u.c.normal("train")
        jobs = list(product(MODES, [0,1], ["p0"], [*range(16), *range(32,48)]))
        work = gradients.one
    start = perf_counter()
    files = []
    with src.get_context("fork").Pool(workers) as pool:
        for f in pool.imap_unordered(work, jobs):
            files.append(f)
            if len(files) % (100 if group == "runs" else 32) == 0:
                print(group, len(files), round(perf_counter()-start, 1), flush=True)
    assert len(set(files)) == len(jobs) and stamp == verify()
    src.dump(ROOT/(group+".json"), dict(stamp=stamp, workers=workers, wall=perf_counter()-start,
             files={f:sha(dest/f) for f in sorted(files)}))
    print("VERIFIED", group, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))

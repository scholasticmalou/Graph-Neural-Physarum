"""Build disjoint C3 panels. Runtime inputs: gain and initial power only."""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy
from scipy.optimize import linprog

from .action_space import Scene
from .decision_audit import C, COUNT, SEED, GAMMA, paired_gains, direct_lp, qos, eliminate

SPLITS = {"train": (1731001, 1024), "valid": (1731002, 128), "test": (1731003, 256)}
DATA = Path("data")
PROTOCOL = Path("experiments/protocols/GENFP_COORDINATION_C3_2026-12-17.md")


def digest(x):
    return hashlib.sha256(x.read_bytes() if isinstance(x, Path) else x).hexdigest()


def make_gains(seed, count):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        yield dict(paired_gains(rng))[2000]


def reference(h):
    try:
        return direct_lp(h, C), 0
    except RuntimeError:
        rows = GAMMA*h[:C].copy()
        np.fill_diagonal(rows, -h.diagonal()[:C])
        lp = linprog(np.ones(len(h)), A_ub=rows, b_ub=np.full(C, -GAMMA),
                     bounds=(0, 1), method="highs-ds", options={"presolve": False})
        if lp.status not in (0, 2):
            raise RuntimeError(lp.message)
        return lp.x if lp.success else None, 1


def prepare(h):
    ref, retries = reference(h)
    _, a, _ = eliminate(*qos(h, C))
    assert (a is not None and a.max() <= 1+1e-10) == (ref is not None)
    starts = [np.ones(len(h))]
    scene = Scene(h, C)
    residual = 0.
    if ref is not None:
        scene.state(ref)
        b, residual = scene.projection()
        starts.extend([b, scene.continuation(b)])
    return starts, dict(kkt=residual, direct_retry=retries, **scene.bill)


def main():
    DATA.mkdir(exist_ok=True)
    seen = {digest(h.tobytes()) for seed in (SEED, SEED+1) for h in make_gains(seed, COUNT)}
    meta = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                protocol=digest(PROTOCOL), files={})
    with ProcessPoolExecutor(max_workers=4) as pool:
        for name, (seed, count) in SPLITS.items():
            start = time.perf_counter()
            path = DATA/(name+".npz")
            gains = np.stack(list(make_gains(seed, count)))
            hashes = [digest(h.tobytes()) for h in gains]
            assert len(set(hashes)) == count and seen.isdisjoint(hashes)
            seen.update(hashes)
            if not path.exists():
                path_dir = DATA/name
                path_dir.mkdir(exist_ok=True)
                todo = [i for i in range(count) if not (path_dir/f"{i}.json").exists()]
                for i, (starts, bill) in zip(todo, pool.map(prepare, gains[todo])):
                    (path_dir/f"{i}.json").write_text(json.dumps(
                        dict(starts=np.array(starts).tolist(), bill=bill, sha=hashes[i])))
                ids, xs, scenes, possible, logs = [], [], [], [], []
                for i in range(count):
                    item = json.loads((path_dir/f"{i}.json").read_text())
                    assert item["sha"] == hashes[i]
                    for j, p in enumerate(item["starts"]):
                        ids.append(i)
                        xs.append(p)
                        scenes.append(j)
                    possible.append(len(item["starts"]) == 3)
                    logs.append(item["bill"])
                np.savez(path, h=gains, p=xs, ids=ids, stage=scenes, feasible=possible)
            with np.load(path) as data:
                assert np.array_equal(gains, data["h"])
                logs = [json.loads((DATA/name/f"{i}.json").read_text())["bill"] for i in range(count)]
                meta["files"][name] = dict(seed=seed, n=count, feasible=int(data["feasible"].sum()),
                                           items=len(data["ids"]), sha=digest(path), hashes=hashes,
                                           seconds=time.perf_counter()-start,
                                           kkt=max(r["kkt"] for r in logs),
                                           costs={k:sum(r.get(k,0) for r in logs)
                                                  for k in ("direct_retry","lp","lines","retries")})
            print(name, {k:v for k,v in meta["files"][name].items() if k != "hashes"})
    (DATA/"manifest.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

"""Independently verify the C3-D archive, including all saved power trajectories."""
import argparse
import json
from pathlib import Path
import tarfile

import numpy as np
import torch

from .c3_gate_report import requirements
from .decision_audit import C, COUNT, GAMMA, SEED, TARGET
from .delayed import run
from .policy_c3 import Coordinator, STEPS
from .prepare_c3 import digest, make_gains
from .report_c3 import load, save
from .verify_c3_credit import audit_power


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_lock(root, old, prev):
    held = root/"held"
    lock = read(held/"lock.json")
    assert read(held/"gate.json")["code"] == lock
    assert read(held/"finished.json") == dict(
        lock=digest(held/"lock.json"), fresh=digest(held/"draws.npz"),
        runner=digest(Path(__file__).with_name("finish_opportunity.py")))
    sources = {"experiments": Path("."), "credit": prev, "runs": old}
    archived = []
    for path, sha in lock["hashes"].items():
        file = sources.get(path.split("/")[0], root)/path
        if path.endswith("/confirm_opportunity.py") and digest(file) != sha:
            # The first postprocessing call passed an extra argument. The locked
            # version and its separately hashed continuation are retained.
            with tarfile.open(root/"confirm_d.tgz") as tar:
                assert digest(tar.extractfile(path).read()) == sha
            archived.append(path)
        else:
            assert digest(file) == sha, path

    for seed in (0, 1):
        ref = read(prev/f"credit/use_post_net_{seed}/history.json")
        for arm in ("reach/help", "distributed/credit", "distributed/both"):
            folder = root/f"{arm}_{seed}"
            record = read(folder/"history.json")
            assert record["sha"] == digest(folder/"last.pt")
            for k in ("init", "order", "seed"):
                assert record["config"][k] == ref["config"][k]
            for k in ("epoch", "lr", "updates"):
                assert [r[k] for r in record["rows"]] == [r[k] for r in ref["rows"]]
            assert len(record["rows"]) == 24 and sum(r["updates"] for r in record["rows"]) == 504
    meta = read(held/"draws.json")
    regenerated = list(make_gains(lock["seed"], lock["size"]))
    assert meta["sha"] == digest(held/"draws.npz")
    with np.load(held/"draws.npz") as data:
        h = data["h"]
    hashes = [digest(a.tobytes()) for a in h]
    assert hashes == meta["hashes"]
    # libm varies across platforms. Compare exact hashes within a given build.
    np.testing.assert_allclose(h, regenerated, atol=0, rtol=1.e-12)
    old_ids = {k for split in read(old/"data/manifest.json")["files"].values()
               for k in split["hashes"]}
    old_ids.update(read(prev/"data/confirm.json")["hashes"])
    early = {digest(a.tobytes()) for n in (SEED, SEED+1) for a in make_gains(n, COUNT)}
    assert early.isdisjoint(digest(a.tobytes()) for a in regenerated)
    assert len(set(hashes)) == lock["size"] and not old_ids.intersection(hashes)
    return dict(locked=len(lock["hashes"]), archived=archived, excluded=len(old_ids)+len(early))


def audit_service(h, power, rows):
    # Direct scalar-channel contraction, independent of the network's margin map.
    direct = h.diagonal(axis1=1, axis2=2)[:, :C]
    cross = h[:, :C].copy()
    cross[:, np.arange(C), np.arange(C)] = 0
    noise = 1 + np.einsum("bij,btj->bti", cross, power)
    r = np.log2(1 + direct[:, None]*power[:, :, :C]/noise)
    served = r >= TARGET-1.e-8
    drops = int((served[:, :-1] & ~served[:, 1:]).sum())
    deficit = np.maximum(TARGET-r, 0.).mean(2)
    np.testing.assert_allclose(deficit[:, -1], rows.loss, rtol=0, atol=1.e-10)
    np.testing.assert_allclose(deficit[:, 1:].sum(1), rows.area, rtol=0, atol=1.e-9)
    for t in (1, 7):
        np.testing.assert_array_equal(served[:, t].all(1), rows[f"reached{t}"])
    return drops


def power(folder, arm, seed):
    with np.load(folder/f"{arm}_{seed}.npz") as data:
        return data["power"]


def earliest_lock(h, p):
    """First state from which no legal sequence can finish by T, even with L1 relaxed."""
    direct = h.diagonal(axis1=1, axis2=2)[:, :C]
    cross = h[:, :C].copy()
    cross[:, np.arange(C), np.arange(C)] = 0
    # Each prefix independently receives exactly its remaining number of updates.
    y = p.copy()
    for k in range(STEPS, 0, -1):
        noise = 1 + np.einsum("bij,btj->bti", cross, y[:, :k])
        y[:, :k, :C] = np.minimum(y[:, :k, :C], GAMMA*noise/direct[:, None])
        y[:, :k, C:] = 0.
    noise = 1 + np.einsum("bij,btj->bti", cross, y)
    lost = (np.log2(1 + direct[:, None]*y[:, :, :C]/noise) < TARGET-1.e-8).any(2)
    assert not (lost[:, :-1] & ~lost[:, 1:]).any()
    return np.where(lost.any(1), lost.argmax(1), STEPS+1)


@torch.no_grad()
def panel(root, path, name):
    folder = root/"held"/name
    record = read(folder/"done.json")
    assert digest(path) == record["panel"]
    for file, sha in record["files"].items():
        assert digest(folder/file) == sha, file
    with np.load(path) as data:
        ids, stage, flags = data["ids"], data["stage"], data["feasible"]
        x, h = data["p"], data["h"][ids]
    np.testing.assert_array_equal(ids[stage == 0], np.arange(len(flags)))
    for s in (1, 2):
        np.testing.assert_array_equal(ids[stage == s], np.flatnonzero(flags))
    scores = load(folder/"scores.csv")
    audited = []
    for file in sorted(folder.glob("*.npz")):
        arm, seed = file.stem.rsplit("_", 1)
        seed = int(seed)
        rows = scores[(scores.arm == arm) & (scores.seed == seed)]
        np.testing.assert_array_equal(rows.draw, ids)
        np.testing.assert_array_equal(rows.stage, np.array(list("ABC"))[stage])
        np.testing.assert_array_equal(rows.possible, flags[ids])
        p = power(folder, arm, seed)
        assert p.shape == (len(ids), STEPS+1, x.shape[1])
        budget, err = audit_power(h, x, p, rows)
        drops = audit_service(h, p, rows)
        if arm in ("credit", "shift", "relay", "use_post_net"):
            assert drops == 0
        audited.append(dict(arm=arm, seed=seed, l1=budget, rate_error=err, drops=drops))
    assert len(audited) == 12
    max_seed, max_start, max_served = 0., 0., 0.
    late = []
    sel = (stage == 0) & flags[ids]
    for seed in (0, 1):
        net = Coordinator().double()
        ckpt = root/f"distributed/credit_{seed}/last.pt"
        net.load_state_dict(torch.load(ckpt, weights_only=True, map_location="cpu")["model"])
        d2 = power(folder, "credit", seed)
        for arm in ("shift", "relay"):
            actual = power(folder, arm, seed)
            if arm == "relay":
                a, b = (earliest_lock(h[sel], q[sel]) for q in (d2, actual))
                for label, times in (("credit", a), ("relay", b)):
                    records = scores[(scores.arm == label) & (scores.seed == seed)]
                    np.testing.assert_array_equal(times > STEPS, records["last"][sel])
                late.extend(dict(seed=seed, draw=i, credit=t, relay=u)
                            for i, t, u in zip(ids[sel], a, b))
            max_start = max(max_start, float(abs(actual[:, :2]-d2[:, :2]).max()))
            max_served = max(max_served, float(abs(actual[stage != 0]-d2[stage != 0]).max()))
            cpu = run(torch.from_numpy(h), torch.from_numpy(x), arm, net.eval(), trace=True)[1]
            max_seed = max(max_seed, float(abs(cpu.numpy()-actual).max()))
    assert max_start < 1.e-12 and max_served < 1.e-7 and max_seed < 1.e-7
    gates = {g["reference"]: bool(g["joint"]) for g in requirements(folder)
             if g["target"] == "relay"}
    save(folder/"replayed.csv", audited)
    save(folder/"relaxed_deadline.csv", late)
    return dict(draws=len(flags), feasible=int(flags.sum()), starts=len(ids),
                power_trajectories=len(audited)*len(ids), max_l1=max(a["l1"] for a in audited),
                max_rate_error=max(a["rate_error"] for a in audited), first=max_start,
                served=max_served, cpu_vs_cuda=max_seed, vs_E=gates["use_post_net"],
                vs_initial=gates["now_scale"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("root", "old", "prev"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    out = verify_lock(args.root, args.old, args.prev)
    out["valid"] = panel(args.root, args.old/"data/valid.npz", "valid")
    out["fresh"] = panel(args.root, args.root/"held/draws.npz", "fresh")
    result = json.dumps(out, indent=2)
    (args.root/"held/audit.json").write_text(result, encoding="utf-8")
    print(result)

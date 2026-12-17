"""C3-M: frozen prefix interventions. No fitted predictor participates in rollout."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch

from .action_space import BUDGET
from .c3_opportunity import factors
from .constraint_requests import Opportunity, evidence, match_moves
from .delayed import relay, run
from .policy_c3 import STEPS, TARGET, Coordinator, mv, limit
from .prepare_c3 import digest
from .refresh_policy import Refresh
from .response_price import credit, features

OUT = Path("marginal")
PROTOCOL = Path("experiments/protocols/GENFP_C3_MARGINAL_2026-12-17.md")
PANELS = {"train": Path("data/train.npz"), "valid": Path("data/valid.npz"),
          "replay": Path("held/draws.npz")}
VARIANTS = 8


def fork(scene, route, net, x, memory, previous, earlier):
    obs = scene.observe(x)
    cap, plan, z = factors(scene, x, obs)
    m = obs[2]
    s = scene.u*obs[0][:, :scene.count]
    local = (-(m+z)/.01).softmax(1) + credit(m, z, s)
    request = relay(m, z, s, previous)
    results = []
    for price in (local, local+request):
        b = mv(scene.k.transpose(1, 2), price)
        score, new_memory = net(scene.inputs(x, obs, plan, b), memory)
        use = score.sigmoid()
        raw = cap*use
        factor = BUDGET/raw.sum(1, True).clamp_min(BUDGET)
        results.append((-raw*factor, new_memory))
    # For this archived task, decreasing a coordinate has response -K.
    sent = route.send(factor*use*(-b).relu())
    return results, sent, m, evidence(m, s, z, request, earlier)


def variants(x, off, on):
    (a, m), (b, n) = off, on
    c, d = match_moves(a, b)
    # Each group of four is ordered 00,10,01,11 (action first, write second).
    moves = torch.stack((a, b, a, b, c, d, c, d), 1)
    states = torch.stack((m, m, n, n, m, m, n, n), 0)
    memory = states.view(VARIANTS, len(x), x.shape[1], -1).transpose(0, 1)
    return moves, memory.flatten(0, 2)


def suffix(scene, net, x, memory, steps):
    """All post-intervention steps are D2; only the action and GRU write can differ."""
    for _ in range(steps):
        obs = scene.observe(x)
        f, cap, _ = features(scene, x, obs, "credit")
        score, memory = net(f, memory)
        x = x - limit(cap*score.sigmoid())
    rate = scene.observe(x)[1]
    gap = (TARGET-rate[:, :scene.count]).relu()
    metrics = torch.stack(((gap.amax(1)<=1e-8).to(x.dtype), gap.mean(1), rate.mean(1)), 1)
    return metrics.view(-1, VARIANTS, 3), x.view(-1, VARIANTS, x.shape[-1])


@torch.no_grad()
def audit(h, x, net):
    scene = Refresh(h)
    route = Opportunity.from_actions(-scene.k, torch.ones_like(x))
    expanded = Refresh(h.repeat_interleave(VARIANTS, 0))
    earlier = scene.observe(x)[2]
    pending = torch.zeros_like(earlier)
    memory = None
    start = x
    path = [x]
    traces, forks, totals, records = [], [], [], []
    for t in range(STEPS):
        (off, on), pending, earlier, view = fork(scene, route, net, x, memory, pending, earlier)
        if t == 0:
            torch.testing.assert_close(off[0], on[0], atol=0., rtol=0.)
        else:
            moves, alternate = variants(x, off, on)
            stats, positions = suffix(expanded, net, (x[:, None]+moves).flatten(0, 1),
                                      alternate, STEPS-t-1)
            forks.append(positions[:, [0, 3]])
            totals.append(moves.abs().sum(-1))
            traces.append(stats)
            records.append(torch.stack(tuple(view.values()), 1))
        x, memory = x+on[0], on[1]
        path.append(x)
    path = torch.stack(path, 1)
    ends = torch.stack(forks, 1)
    states = torch.stack(traces, 1)
    volume = torch.stack(totals, 1)
    # Consecutive pairs share exactly the same strategy on their common endpoint.
    torch.testing.assert_close(ends[:, 1:, 0], ends[:, :-1, 1], atol=1.e-7, rtol=0.)
    torch.testing.assert_close(states[:, 1:, 0], states[:, :-1, 3], atol=1.e-8, rtol=0.)
    torch.testing.assert_close(volume[:, :, 4:], volume[:, :, 4:5].expand(-1, -1, 4),
                               atol=1.e-12, rtol=0.)
    assert volume.max() <= BUDGET+1.e-9
    prefix = torch.cat((ends[:, :1, 0], ends[:, :, 1]), 1)
    for mode, observed in (("relay", path), ("off", prefix[:, :1])):
        expected = run(h, start, mode, net, trace=True)[1]
        if mode == "off":
            expected = expected[:, -1:]
        torch.testing.assert_close(observed, expected, atol=1.e-7, rtol=0.)
    return dict(path=path, power=prefix, outcome=states, volume=volume,
                evidence=torch.stack(records, 1)), list(view)


def inputs():
    lock = json.loads(Path("held/lock.json").read_text())
    for name, sha in lock["hashes"].items():
        if name.startswith("experiments/coordination/") and not name.endswith("confirm_opportunity.py"):
            assert digest(Path(name)) == sha, name
    for label, old in (("valid", "valid"), ("replay", "fresh")):
        assert digest(PANELS[label]) == json.loads(Path(f"held/{old}/done.json").read_text())["panel"]
    manifest = json.loads(Path("data/manifest.json").read_text())
    assert digest(PANELS["train"]) == manifest["files"]["train"]["sha"]
    return lock


def model(seed, device, lock):
    path = Path(f"distributed/credit_{seed}/last.pt")
    assert digest(path) == lock["hashes"][path.as_posix()]
    net = Coordinator().to(device, dtype=torch.double)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    return net.eval()


def gate(lock):
    with np.load(PANELS["valid"]) as a:
        h = torch.from_numpy(a["h"][:8])
        sel = np.flatnonzero(a["stage"] == 0)[:len(h)]
    errors = {}
    for device in (("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)):
        for seed in (0, 1):
            track = h.to(device)
            run_data, _ = audit(track, torch.ones_like(track[:, :, 0]), model(seed, device, lock))
            with np.load(f"held/valid/relay_{seed}.npz") as saved:
                ref = torch.from_numpy(saved["power"][sel])
            value = run_data["path"].cpu()
            torch.testing.assert_close(value, ref, atol=1.e-7, rtol=0)
            errors[f"{seed}_{device}_vs_saved"] = (value-ref).abs().max().item()
    return errors


def collect(label, seed, lock, batch, device):
    torch.set_num_threads(1)
    f = OUT/f"{label}_{seed}.npz"
    if f.exists():
        assert digest(f) == json.loads(f.with_suffix(".json").read_text())["sha"]
        return
    net = model(seed, device, lock)
    with np.load(PANELS[label]) as data:
        h, x = data["h"], data["p"][data["stage"] == 0]
        np.testing.assert_array_equal(data["ids"][data["stage"] == 0], np.arange(len(h)))
        flags = data["feasible"]
    start = time.perf_counter()
    parts = []
    for j in range(0, len(h), batch):
        record, fields = audit(torch.from_numpy(h[j:j+batch]).to(device),
                               torch.from_numpy(x[j:j+batch]).to(device), net)
        parts.append({k:v.cpu().numpy() for k,v in record.items()})
    values = {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    assert all(np.isfinite(v).all() for v in values.values())
    meta = dict(n=len(h), batch=batch, seconds=time.perf_counter()-start, device=device)
    if label in ("valid", "replay"):
        source = Path("held")/("fresh" if label == "replay" else "valid")
        with np.load(PANELS[label]) as raw:
            sel = raw["stage"] == 0
        for arm, result in (("credit", values["power"][:, 0]), ("relay", values["path"])):
            with np.load(source/f"{arm}_{seed}.npz") as old:
                initial = old["power"][sel]
            error = abs(result-(initial if arm=="relay" else initial[:, -1])).max()
            meta[arm+"_maxerr"] = float(error)
            assert error < 1.e-7
    np.savez_compressed(f, **values, possible=flags, fields=fields)
    meta["sha"] = digest(f)
    f.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(label, seed, meta, flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=["gate", "run"])
    cli.add_argument("--batch", type=int, default=24)
    args = cli.parse_args()
    torch.set_num_threads(1)
    lock = inputs()
    OUT.mkdir(exist_ok=True)
    record = OUT/"gate.json"
    hashes = {str(f):digest(f) for f in [PROTOCOL, Path(__file__),
              Path(__file__).with_name("constraint_requests.py"), Path("held/lock.json"), *PANELS.values()]}
    if args.command=="gate":
        errors = gate(lock)
        print(errors)
        record.write_text(json.dumps(dict(hashes=hashes, errors=errors), indent=2))
    else:
        assert json.loads(record.read_text())["hashes"] == hashes
        jobs = [(label, seed, lock, args.batch) for label in PANELS for seed in (0, 1)]
        if torch.cuda.is_available():
            for job in jobs:
                collect(*job, "cuda")
        else:
            with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
                pending = [pool.submit(collect, *job, "cpu") for job in jobs]
                for future in pending:
                    future.result()


if __name__=="__main__":
    main()

"""Held-out wireless evaluation for C3 refresh, paired at the graph level."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import time

import numpy as np
import torch

from .decision_audit import C, SEED, COUNT
from .evaluate_c3 import models, replay, metrics
from .fit_refresh import ARMS, ROOT, fingerprints
from .policy_c3 import Coordinator, trajectory
from .prepare_c3 import DATA, digest, make_gains, prepare
from .refresh_policy import roll
from .report_c3 import save, panels, selected, summarize, load
from .train_c3 import EPOCHS

CONFIRM_SEED = 1731017
CONFIRM_COUNT = 512


def confirm_panel():
    path = DATA/"confirm.npz"
    if path.exists():
        assert digest(path) == json.loads(path.with_suffix(".json").read_text())["sha"]
        return path
    h = np.stack(list(make_gains(CONFIRM_SEED, CONFIRM_COUNT)))
    prior = json.loads((DATA/"manifest.json").read_text())["files"]
    old = {v for split in prior.values() for v in split["hashes"]}
    old.update(digest(a.tobytes()) for seed in (SEED, SEED+1) for a in make_gains(seed, COUNT))
    hashes = [digest(a.tobytes()) for a in h]
    assert len(set(hashes)) == len(h) and old.isdisjoint(hashes)
    ids, xs, phases, flags, logs = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, (starts, log) in enumerate(pool.map(prepare,h)):
            for phase, point in enumerate(starts):
                ids.append(i)
                xs.append(point)
                phases.append(phase)
            flags.append(len(starts) == 3)
            logs.append(log)
    np.savez(path, h=h, ids=ids, p=xs, stage=phases, feasible=flags)
    path.with_suffix(".json").write_text(json.dumps(dict(seed=CONFIRM_SEED, sha=digest(path),
        n=len(h), possible=sum(flags), hashes=hashes, costs=logs), indent=2))
    return path


def load_networks(root, arms, code, device):
    nets = {}
    for seed in (0,1):
        for arm in arms:
            folder = root/f"{arm}_{seed}"
            record = json.loads((folder/"history.json").read_text())
            assert digest(folder/"last.pt") == record["sha"]
            ckpt = torch.load(folder/"last.pt", map_location="cpu", weights_only=True)
            assert ckpt["config"] == record["config"] and ckpt["config"]["code"] == code
            assert len(ckpt["rows"]) == EPOCHS and sum(r["updates"] for r in ckpt["rows"]) == 504
            model = Coordinator().to(device, dtype=torch.float64)
            model.load_state_dict(ckpt["model"])
            nets[arm,seed] = model.eval()
    return nets


def policies():
    result = {}
    for (arm,seed),net in models().items():
        result[arm,seed] = partial(trajectory, arm=arm, model=net, trace=True)
    for arm in ("stay","half","ray","now_rule","post_rule"):
        result[arm,-1] = partial(trajectory, arm=arm, trace=True)
    for (arm,seed),net in load_networks(ROOT, ARMS, fingerprints(),"cuda").items():
        result[arm,seed] = partial(roll, mode=arm, model=net, trace=True)
        if arm.startswith("slack"):
            result[arm+"_swap",seed] = partial(roll, mode=arm, model=net, swap=True, trace=True)
    for rule in ("now_half","now_all","now_load","now_price","post_price"):
        name = "slack_"+rule
        result[name,-1] = partial(roll, mode=name, trace=True)
    return result


def paired_stats(data, targets):
    rng = np.random.default_rng(1731010)
    out = []
    for stage, panel in panels(data):
        if stage == "full":
            continue
        names = sorted(set(panel.arm))
        n = len(set(panel.draw))
        bootstrap = rng.integers(n,size=(10000,n))
        for target in targets:
            for other in names:
                if target == other:
                    continue
                a, b = [], []
                for seed in (0,1):
                    q = selected(panel, other, seed)
                    if not len(q):
                        q = selected(panel,other,-1)
                    a.append(q)
                    r = selected(panel,target,seed)
                    b.append(r)
                    assert np.array_equal(q.draw, r.draw) and len(q) == n
                for field in ("last","kept","ever","area","gain","gain_kept","safe_improve"):
                    key = field if field != "gain_kept" else "gain"
                    common = np.stack([((v.kept > 0) & (u.kept > 0)) for u,v in zip(a,b)])
                    def value(s):
                        return (s.kept * (s.gain > 1.e-5)) if key == "safe_improve" else s[key]
                    diff = np.stack([value(v)-value(u) for u,v in zip(a,b)])
                    mask = common if field=="gain_kept" else np.ones_like(common)
                    ok = mask.any(0)
                    arr = (diff*mask).sum(0)[ok]/mask.sum(0)[ok]
                    mean,lo,hi = np.nan,np.nan,np.nan
                    if len(arr):
                        idx = bootstrap if len(arr)==n else np.random.default_rng(1731010).integers(
                            len(arr), size=(10000,len(arr)))
                        mean = arr.mean()
                        lo,hi = np.quantile(arr[idx].mean(axis=1), [.025,.975])
                    out.append(dict(stage=stage,target=target,other=other,field=field,n=n,
                                    graphs=len(arr),pairs=mask.sum(),common0=common[0].sum(),
                                    common1=common[1].sum(),avg=mean,low=lo,high=hi,
                                    seed0=diff[0][mask[0]].mean() if mask[0].any() else np.nan,
                                    seed1=diff[1][mask[1]].mean() if mask[1].any() else np.nan))
    return out


@torch.no_grad()
def evaluate(path, dest, runs, targets, keep):
    dest.mkdir(parents=True, exist_ok=False)
    with np.load(path) as data:
        ids, stage, feasible = data["ids"],data["stage"],data["feasible"]
        x = torch.from_numpy(data["p"]).cuda()
        array = data["h"][ids]
        h = torch.from_numpy(array).cuda()
    rows, bill = [], []
    for (arm, seed), policy in runs.items():
        policy(h, x)
        torch.cuda.synchronize()
        elapsed = []
        for _ in range(3):
            t0 = time.perf_counter()
            rates, power, plans = policy(h, x)
            torch.cuda.synchronize()
            elapsed.append(time.perf_counter()-t0)
        arrays = [v.cpu().numpy() for v in (rates, power, plans)]
        error = replay(array,arrays[1], arrays[0])
        values = metrics(*arrays)
        if arm.startswith("slack"):
            # A protected individual that is above threshold cannot cross below it.
            low = arrays[0][:,:,:C] >= 1.5-1e-8
            assert not (low[:,:-1] & ~low[:,1:]).any()
        if keep and (arm in targets or arm in ("now_scale","post_write")):
            np.savez_compressed(dest/f"{arm}_{seed}.npz",power=arrays[1])
        for i, idx in enumerate(ids):
            row = dict(arm=arm,seed=seed,variant="orig",draw=int(idx),stage="ABC"[stage[i]],
                       possible=int(feasible[idx]))
            row.update({k:float(v[i]) for k,v in values.items()})
            rows.append(row)
        bill.append(dict(arm=arm,seed=seed,ms=np.median(elapsed)*1000,n=len(ids),maxerr=error))
    save(dest/"scores.csv",rows)
    save(dest/"cost.csv",bill)
    table = load(dest/"scores.csv")
    summary = summarize(table)
    save(dest/"summary.csv",summary)
    save(dest/"paired.csv",paired_stats(table,targets))
    for r in summary:
        if r["stage"]=="A":
            print(r["arm"],r["seed"],r["last"],r["kept"],round(r["rate"],4),
                  *[(s["kept"],round(float(s["gain"]),3)) for s in summary
                    if s["arm"]==r["arm"] and s["seed"]==r["seed"] and s["stage"] in "BC"])
    (dest/"done.json").write_text(json.dumps(dict(panel=digest(path),
        files={p.name:digest(p) for p in dest.iterdir() if p.is_file()}),indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=("valid","test","confirm"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    panel = confirm_panel() if args.panel == "confirm" else DATA/(args.panel+".npz")
    evaluate(panel,ROOT/args.panel,policies(),["slack_now_net","slack_post_net"],args.panel!="valid")

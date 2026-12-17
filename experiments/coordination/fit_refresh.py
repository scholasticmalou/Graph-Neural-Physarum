"""Budget-locked C3 successor; contains no test policy scoring."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from .policy_c3 import Coordinator, loss_parts
from .prepare_c3 import DATA, digest
from .refresh_policy import roll
from .train_c3 import BATCH, EPOCHS, RUNS, dataset, initial_hash

ARMS = ("stock_now_net", "slack_now_net", "slack_post_net", "stock_post_net")
ROOT = Path("refresh")
PROTOCOL_R = Path("experiments/protocols/GENFP_C3_REFRESH_2026-12-17.md")


def fingerprints():
    paths = [Path(__file__).with_name(p+".py") for p in
             ("fit_refresh", "refresh_policy", "policy_c3", "train_c3")]
    return {p.name:digest(p) for p in paths+[PROTOCOL_R, DATA/"manifest.json"]}


def original(seed):
    return json.loads((RUNS/f"now_scale_{seed}"/"history.json").read_text())["config"]


def init(seed, size, device):
    torch.manual_seed(seed)
    net = Coordinator().to(device, dtype=torch.float64)
    rng = np.random.default_rng(1731100+seed)
    order = np.stack([rng.permutation(size) for _ in range(EPOCHS)])
    ref = original(seed)
    assert initial_hash(net) == ref["init"] and digest(order.tobytes()) == ref["order"]
    return net, torch.from_numpy(order).to(device)


def gate(device):
    train = dataset("train", device)
    net, order = init(0, len(train[1]), device)
    select = order[0, :12]
    h, x = train[0][train[1][select]], train[2][select]
    original_p = {}
    checks = {}
    for arm in ARMS:
        net.zero_grad(set_to_none=True)
        rate, p, d = roll(h, x, arm, net, trace=True)
        assert p.min() >= -1e-12 and p.max() <= 1+1e-12
        assert p.diff(dim=1).abs().sum(2).max() < 10+1e-9
        assert p.diff(dim=1).max() < 1e-10
        original_p[arm] = p.detach()
        loss_parts(rate).sum().backward()
        norm = float(net.read[-1].weight.grad.norm())
        assert norm > 0 and all(torch.isfinite(t.grad).all() for t in net.parameters())
        checks[arm] = norm
    for kind in ("slack", "stock"):
        assert torch.equal(original_p[kind+"_now_net"], original_p[kind+"_post_net"])
    with torch.no_grad():
        net.read[-1].weight.normal_(0., .1)
        net.read[-1].bias.fill_(.3)
        perm = torch.cat([torch.randperm(50), torch.randperm(50)+50]).to(device)
        for arm in ARMS:
            r, p, _ = roll(h, x, arm, net, trace=True)
            rp = roll(h[:,perm][:,:,perm], x[:,perm], arm, net)
            torch.testing.assert_close(rp, r[:,:,perm], rtol=1e-7, atol=1e-7)
            if arm.startswith("slack"):
                good = r[:,:,:50] >= 1.5-1e-8
                assert not (good[:,:-1] & ~good[:,1:]).any()
        effect = (roll(h,x,ARMS[1],net)-roll(h,x,ARMS[2],net)).abs().max()
        assert effect > 1e-7
    # Finite difference on strictly interior input and unsaturated random readout.
    p = x.new_full((2,100), .43, requires_grad=True)
    direction = torch.randn_like(p)
    for arm in ARMS[:3]:
        def fn(v):
            return roll(h[:2], v, arm, net, steps=3)[:,-1].mean()
        deriv = (torch.autograd.grad(fn(p), p)[0]*direction).sum()
        fd = (fn(p+1e-7*direction)-fn(p-1e-7*direction))/2e-7
        torch.testing.assert_close(deriv, fd, rtol=2e-4, atol=5e-7)
        checks["FD_"+arm] = float(abs(deriv-fd.detach()))
    return checks


def fit(task, train, valid):
    arm, seed = task.rsplit("_", 1)
    seed = int(seed)
    assert seed in (0, 1) and arm in ARMS
    root = ROOT/task
    root.mkdir(exist_ok=True, parents=True)
    net, order = init(seed, len(train[1]), "cuda")
    desc = dict(arm=arm, seed=seed, code=fingerprints(), init=initial_hash(net),
                order=digest(order.cpu().numpy().tobytes()), device=os.getenv("CUDA_VISIBLE_DEVICES"))
    opt = torch.optim.Adam(net.parameters(), lr=.003)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS-1, eta_min=.0003)
    dest = root/"last.pt"
    rows = []
    if dest.exists():
        saved = torch.load(dest, weights_only=True, map_location="cuda")
        assert saved["config"]["code"] == desc["code"]
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        lr.load_state_dict(saved["scheduler"])
        rows = saved["rows"]
    for ep in range(len(rows), EPOCHS):
        net.train()
        start = time.perf_counter()
        values = []
        for i in order[ep].split(BATCH):
            opt.zero_grad(set_to_none=True)
            parts = loss_parts(roll(train[0][train[1][i]], train[2][i], arm, net))
            parts.sum().backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            values.append(torch.cat([parts.detach(), norm.reshape(1)]))
            opt.step()
        net.eval()
        with torch.no_grad():
            vparts = loss_parts(roll(valid[0][valid[1]], valid[2], arm, net))
        arr = torch.stack(values).cpu().numpy()
        norms = arr[:,2]
        assert np.isfinite(arr).all() and torch.isfinite(vparts).all()
        row = dict(epoch=ep+1, lr=opt.param_groups[0]["lr"], validation=vparts.cpu().tolist(),
                   train=arr[:,:2].mean(0).tolist(), clipped=int((norms>1).sum()),
                   updates=len(arr), grad_first=float(norms[0]), grad_max=float(norms.max()),
                   grad_median=float(np.median(norms)), seconds=time.perf_counter()-start)
        rows.append(row)
        if ep < EPOCHS-1:
            lr.step()
        tmp = dest.with_suffix(".tmp")
        torch.save(dict(config=desc, rows=rows, model=net.state_dict(),
                        optimizer=opt.state_dict(), scheduler=lr.state_dict()), tmp)
        tmp.replace(dest)
        print(task, row, flush=True)
    (root/"history.json").write_text(json.dumps(dict(config=desc,rows=rows,sha=digest(dest)), indent=2))


def launch(devices):
    assert json.loads((ROOT/"gate.json").read_text())["code"] == fingerprints()
    tasks = [f"{arm}_{seed}" for seed in (0,1) for arm in ARMS
             if not (ROOT/f"{arm}_{seed}"/"history.json").exists()]
    info = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free",
                                    "--format=csv,noheader,nounits"], text=True)
    free = {r.split(",")[0] for r in info.splitlines() if int(r.split(",")[1])>=23000}
    assert devices and set(devices)<=free and len(set(devices))==len(devices), free
    for i, gpu in enumerate(devices):
        queue = tasks[i::len(devices)]
        if not queue:
            continue
        with (ROOT/f"worker_{gpu}.log").open("ab") as log:
            cmd = [sys.executable,"-B","-u","-m",__spec__.name,"train",*queue]
            proc = subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                start_new_session=True, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        print(proc.pid, gpu, queue)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("gate","launch","train"))
    cli.add_argument("jobs", nargs="*")
    args = cli.parse_args()
    if args.mode == "gate":
        ROOT.mkdir(exist_ok=True)
        info = {dev:gate(dev) for dev in ("cpu","cuda")}
        print(info)
        (ROOT/"gate.json").write_text(json.dumps(dict(**info,code=fingerprints()),indent=2))
    elif args.mode == "launch":
        launch(args.jobs)
    else:
        assert json.loads((ROOT/"gate.json").read_text())["code"] == fingerprints()
        train, valid = [dataset(name,"cuda") for name in ("train","valid")]
        for job in args.jobs:
            fit(job,train,valid)

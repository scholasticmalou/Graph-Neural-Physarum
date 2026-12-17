"""C3 training only. A single seed has identical weights and data order across arms."""

import argparse
import json
import hashlib
import os
from pathlib import Path
import time

import numpy as np
import torch

from .policy_c3 import ARMS, Coordinator, loss_parts, trajectory
from .prepare_c3 import DATA, PROTOCOL, digest

RUNS = Path("runs")
EPOCHS = 24
BATCH = 96


def dataset(name, device):
    manifest = json.loads((DATA/"manifest.json").read_text())
    assert manifest["protocol"] == digest(PROTOCOL)
    file = DATA/(name+".npz")
    assert digest(file) == manifest["files"][name]["sha"]
    with np.load(file) as data:
        return tuple(torch.from_numpy(data[k]).to(device) for k in ("h", "ids", "p"))


def initial_hash(model):
    h = hashlib.sha256()
    for x in model.state_dict().values():
        h.update(x.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def forward(model, bundle, arm, idx):
    h, ids, p = bundle
    rates = trajectory(h[ids[idx]], p[idx], arm, model)
    return loss_parts(rates)


def fit(arm, seed, train, valid):
    torch.manual_seed(seed)
    model = Coordinator().to("cuda", dtype=torch.float64)
    output = RUNS/f"{arm}_{seed}"
    output.mkdir(exist_ok=True, parents=True)
    n = len(train[1])
    rng = np.random.default_rng(1731100+seed)
    order = np.stack([rng.permutation(n) for _ in range(EPOCHS)])
    info = dict(arm=arm, seed=seed, init=initial_hash(model), order=digest(order.tobytes()),
                protocol=digest(PROTOCOL), manifest=digest(DATA/"manifest.json"),
                parameters=sum(p.numel() for p in model.parameters()), torch=str(torch.__version__),
                cuda=os.getenv("CUDA_VISIBLE_DEVICES"), device=torch.cuda.get_device_name(),
                code={p.name:digest(p) for p in (Path(__file__), Path(__file__).with_name("policy_c3.py"))})
    optimizer = torch.optim.Adam(model.parameters(), lr=.003, weight_decay=0.)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS-1, eta_min=.0003)
    ckpt = output/"last.pt"
    rows = []
    if ckpt.exists():
        old = torch.load(ckpt, weights_only=True, map_location="cuda")
        assert all(info[k] == old["config"][k] for k in info if k != "cuda")
        rows = old["rows"]
        model.load_state_dict(old["model"])
        optimizer.load_state_dict(old["optimizer"])
        scheduler.load_state_dict(old["scheduler"])
    order = torch.from_numpy(order).to("cuda")
    for e in range(len(rows), EPOCHS):
        start = time.perf_counter()
        epoch = []
        model.train()
        for idx in order[e].split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            parts = forward(model, train, arm, idx)
            parts.sum().backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            epoch.append(torch.cat([parts.detach(), norm.reshape(1)]))
            optimizer.step()
        model.eval()
        with torch.no_grad():
            check = forward(model, valid, arm, slice(None))
        results = torch.stack(epoch).cpu().numpy()
        norms = results[:, 2]
        row = dict(epoch=e+1, lr=optimizer.param_groups[0]["lr"],
                   pressure=float(results[:, 0].mean()), efficiency=float(results[:, 1].mean()),
                   validation=check.cpu().tolist(), grad_first=float(norms[0]),
                   grad_median=float(np.median(norms)), grad_max=float(norms.max()),
                   clipped=int((norms > 1).sum()), updates=len(norms),
                   seconds=time.perf_counter()-start)
        if not np.isfinite(results).all() or not torch.isfinite(check).all():
            raise ArithmeticError(row)
        rows.append(row)
        if e < EPOCHS-1:
            scheduler.step()
        tmp = ckpt.with_suffix(".tmp")
        torch.save(dict(config=info, model=model.state_dict(), rows=rows,
                        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict()), tmp)
        tmp.replace(ckpt)
        print(arm, seed, json.dumps(row), flush=True)
    (output/"history.json").write_text(json.dumps(dict(config=info, rows=rows,
                                                       sha=digest(ckpt)), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks", nargs="+")
    args = parser.parse_args()
    assert [r["device"] for r in json.loads(Path("gate.json").read_text())] == ["cpu","cuda"]
    torch.set_num_threads(1)
    train = dataset("train", "cuda")
    valid = dataset("valid", "cuda")
    for job in args.tasks:
        arm, seed = job.rsplit("_", 1)
        assert arm in ARMS and seed in ("0", "1")
        fit(arm, int(seed), train, valid)

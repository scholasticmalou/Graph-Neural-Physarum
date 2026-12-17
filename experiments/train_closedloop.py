"""Direct outcome constraints with one policy, two paired initializations."""
import json
import math
from pathlib import Path
import sys
from time import monotonic

import torch
import evaluate_competition as e

t = e.train
a = t.a
STARTS = {"fromW": "w1", "fromM": "margin"}
EPOCHS = (0, 3, 6, 9, 12)


def base(arm, s, device="cpu"):
    m = t.build("path", s, device)
    if arm != "w1":
        assert arm in ("margin", "replay", "path")
        root = Path("prior" if arm == "margin" else "prior/prior") / f"out/{arm}{s}"
        meta = e.read(root/"manifest.json")
        assert meta["initial"] == a.sha256_tensors(m.state_dict())
        assert meta["sha"] == e.digest(root/"e12.pt")
        assert meta["seed"] == s and meta["arm"] == arm
        m.load_state_dict(torch.load(root/"e12.pt", weights_only=True, map_location=device))
    return m.eval()


def result(m, batch, *, check=False):
    old, g, _, _ = batch
    heads = []
    path = t.steps(m, "path", *batch, head_sink=heads.append if old is not None else None)[0]
    c = a.ADAPTER.coordinates(g)
    if old is None:
        return a.water_score(path[-1], c, g, a.ADAPTER)["total"]
    users = g.node_mask & ~g.effective_res_mask()
    # The next forward pass scores the preceding action. T15 needs one final solve.
    ds = [(g.effective_h_min()-h.amin(1)).relu().masked_fill(~users, 0.) for h in heads[1:]]
    ds.append(e.score(g, c, path[-1])[0])
    out = torch.stack(ds, 1)
    if check:
        return out, torch.stack([e.score(g, c, x)[0] for x in path[1:]], 1)
    return out


def excess(y, ref):
    assert y.shape == ref.shape and not ref.requires_grad
    if y.ndim == 1:
        return ((y/ref).log()-math.log(1.02)-1e-8).relu()
    assert y.ndim == 3 and y.shape[1] == 15
    return (((.25+y)/(.25+ref.clamp_min(e.TOL))).log()-1e-8).relu().amax(-1)


def normal(split):
    return t.verify_panels(Path("panels.pt"), "cpu")[0][split]


@torch.no_grad()
def cache(s, head, task):
    m = base("w1" if task == "nominal" else "margin", s)
    ids = torch.arange(64)
    batch = (t.nominal(normal("train")[head], ids) if task == "nominal"
             else a.case(a.blocks("train")[head], ids, task))
    y = result(m, batch)
    assert torch.isfinite(y).all() and not excess(y, y).any()
    torch.save(dict(y=y, model=a.sha256_tensors(m.state_dict()), task=task, head=head, seed=s),
               f"cache/{s}_{head}_{task}.pt")
    print(s, head, task, y.shape, y.mean().item())


def gate(device):
    m = base("w1", 0, device).train()
    ids = torch.arange(4)
    v = lambda x: x.to(device)
    batch = tuple(map(v, a.case(a.blocks("train")[1], ids, "tight")))
    y, replay = result(m, batch, check=True)
    ref = torch.zeros_like(y)
    torch.testing.assert_close(y, replay, rtol=1e-8, atol=1e-9)
    params = [m.readout.weight, m.memory.weight_hh]
    def grad(z):
        return torch.autograd.grad(excess(z, ref).mean(), params, retain_graph=True)
    for x, z in zip(grad(y), grad(replay), strict=True):
        assert x.isfinite().all() and x.norm() > 0
        torch.testing.assert_close(x, z, atol=1e-7, rtol=1e-6)
    d = torch.zeros_like(y)
    d[0, 1, 2] = .1
    assert excess(d, ref).count_nonzero() == 1 and not excess(d, d).any()
    nom = t.nominal(normal("train")[1], ids)
    nom = (None, *map(v, nom[1:]))
    costs = result(m, nom)
    assert not excess(costs*1.02, costs.detach()).any()
    assert (excess(costs*1.03, costs.detach()) > 0).all()
    g = torch.autograd.grad(excess(costs, costs.detach()*.9).mean(), params)
    assert all(x.norm() > 0 and x.isfinite().all() for x in g)
    data = dict(device=device, verified=True, deficit=y.detach().mean().item(), cost=costs.mean().item())
    Path(f"gate_{device}.json").write_text(json.dumps(data))
    print(data)


def train(arm, s):
    for device in ("cpu", "cuda"):
        assert e.read(Path(f"gate_{device}.json"))["verified"]
    root = Path(f"out/{arm}{s}")
    model = base(STARTS[arm], s).train()
    blocks, normals = a.blocks("train"), normal("train")
    source = Path(f"prior/out/margin{s}/manifest.json")
    rows = e.read(source)["history"]
    refs, hashes = {}, {}
    for task in ("tight", "wide", "nominal"):
        teacher = base("w1" if task == "nominal" else "margin", s)
        for head in (0, 1):
            path = Path(f"cache/{s}_{head}_{task}.pt")
            item = torch.load(path, weights_only=True)
            assert (item["task"], item["head"], item["seed"]) == (task, head, s)
            assert item["model"] == a.sha256_tensors(teacher.state_dict())
            refs[task, head] = item["y"]
            hashes[path.name] = e.digest(path)
    opt = torch.optim.AdamW(model.parameters(), lr=a.LR, weight_decay=a.WEIGHT_DECAY)
    root.mkdir()
    history, weights = [], {}
    def save(epoch):
        temp = root/"tmp.pt"
        torch.save(model.state_dict(), temp)
        weights[epoch] = a.sha256_tensors(model.state_dict())
        temp.replace(root/f"e{epoch}.pt")
    save(0)
    for epoch, row in enumerate(rows, 1):
        tic = monotonic()
        task = row["task"]
        assert row["epoch"] == epoch
        steps = []
        order, replay = [torch.tensor(row[k]).split(8) for k in ("order", "replay")]
        for ids, paired in zip(order, replay, strict=True):
            for head in (0, 1):
                opt.zero_grad(set_to_none=True)
                record = {}
                for mode, idx, batch in ((task, ids, a.case(blocks[head], ids, task)),
                                         ("nominal", paired, t.nominal(normals[head], paired))):
                    z = excess(result(model, batch), refs[mode, head][idx])
                    assert z.isfinite().all()
                    (.5*z.mean()).backward()
                    record[mode] = [z.mean().item(), int(z.count_nonzero())]
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), a.GRAD_CLIP, error_if_nonfinite=True)
                opt.step()
                steps.append(dict(record, head=head, norm=norm.item()))
        assert len(steps) == 16
        history.append(dict(epoch=epoch, task=task, steps=steps, seconds=monotonic()-tic))
        (root/"history.json").write_text(json.dumps(history, allow_nan=False))
        if epoch in EPOCHS:
            save(epoch)
        print(arm, s, epoch, round(monotonic()-tic, 1), steps[-1], flush=True)
    assert len(history) == 12
    (root/"manifest.json").write_text(json.dumps(dict(arm=arm, seed=s, source=e.digest(source),
        history=history, weights=weights, cache=hashes), allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    a.enable_strict_determinism(3 if sys.argv[1] == "gate" else 3+100*int(sys.argv[2]))
    if sys.argv[1] == "gate":
        gate(sys.argv[2])
    elif sys.argv[1] == "cache":
        cache(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else:
        train(sys.argv[1], int(sys.argv[2]))

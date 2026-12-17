"""P1e. Apply a scalar to only P0's absolute service term, before the original /3."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
P0 = Path("/mnt/data01/Zhangxuheng/bioai_p0_20261214_AbDi97")
NAME = "GENFP_PRESSURE_SCALE_2026-12-14"
SCALE = .25
sys.path.insert(0, str(P0))
import train_absolute as p

digest, read, trial = p.digest, p.e.read, p.trial
assert digest(P0 / "sealed.json") == "0326cf4bcec1a00963ea89f9b46cc1b72fdfaa59940ab08c002224245c87cb42"
assert digest(P0 / "train_absolute.py") == "2c8e4fde554fdc88e5fb04976986be91ec8b4a0bc6e8709ab616220c455c1fa6"
assert trial.check() == read(P0 / "sealed.json")["gate"]
original_terms = p.terms
original_sources = p.sources


def sources():
    files = [Path(__file__), ROOT/(NAME+".md"), P0/"sealed.json"]
    for key, rec in read(P0/"sealed.json")["runs"].items():
        log = P0/key/"history.json"
        assert digest(log) == rec["history"]
        files.append(log)
    return {**original_sources(), **{str(k): digest(k) for k in files}}


def scaled(val):
    return torch.stack((SCALE * val[0], val[1]))


def terms(*args, **kwargs):
    return scaled(original_terms(*args, **kwargs))


def gate(device):
    p.a.enable_strict_determinism(31)
    ids = torch.arange(2)
    batch = p.u.twins(p.a.blocks("train")[1], ids, ids, "wide", device)
    refs = [torch.load(trial.cache(0, 1, name), weights_only=True)["y"][ids].to(device)
            for name in ("wide", "loose")]
    m = p.make("sec", 0, device).train()
    v = original_terms(m, batch, *refs, False, cost_loss=p.cost_loss)
    pars = tuple(m.parameters())
    raw, new = v[0], scaled(v)[0]
    g0 = torch.autograd.grad(raw, pars, retain_graph=True, allow_unused=True)
    g1 = torch.autograd.grad(new, pars, allow_unused=True)
    norms = []
    for a, b in zip(g0, g1, strict=True):
        if a is None:
            assert b is None
            continue
        torch.testing.assert_close(b, SCALE*a, rtol=1.e-8, atol=1.e-11)
        norms.append(float(a.norm()))
    assert max(norms) > 0
    print("Pressure VJP", device, SCALE, max(norms), flush=True)
    p.gate(device)


def seal():
    for key, old in read(P0/"sealed.json")["runs"].items():
        new = read(ROOT/key/"done.json")
        assert old["initial"] == new["initial"]
        assert all(old["calls"][k] == v for k, v in new["calls"].items() if "iters" not in k)
        x, y = (read(folder/key/"history.json") for folder in (P0, ROOT))
        assert len(x) == len(y) == 192
        assert y[0]["loss"] == [SCALE*x[0]["loss"][0], *x[0]["loss"][1:]]
        for before, after in zip(x, y, strict=True):
            assert all(before[k] == after[k] for k in ("step","task","ids","nom","head","rate"))
    p.lock()


# Only rebind the active process. P0 files, objective helper and caches stay read-only.
p.ROOT = trial.ROOT = ROOT
p.NAME = trial.NAME = NAME
p.terms = trial.u.terms = terms
p.sources = trial.sources = sources

if __name__ == "__main__":
    p.setup()
    if sys.argv[1] == "gate":
        gate(sys.argv[2])
    elif sys.argv[1] == "train":
        trial.train(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1] == "lock":
        seal()
    else:
        raise ValueError(sys.argv)

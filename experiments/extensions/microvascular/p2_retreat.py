"""X27: post-standardization retreat on a locked X25 policy. No fitting or step selection."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
X25 = Path(os.environ["GENFP_X25"])
sys.path.insert(0, str(X25))
from p2_adapt_fit import signature as parent, load
from p2_adapt import batches, read, save, sha, state, torch
from p2_balance_precision import checked
import p2_feedback_eval as evaluation
import p2_feedback_transfer as core

STEM = "GENFP_MICRO_RETREAT_2026-12-16"
LABELS = ("original", "uniform", "A04", "B04", "A20", "B20")
H = {"04": .04, "20": .20}
WEIGHTS = ("2673f913da25e6ec44e40e1875b667392fae2a4a6c0bbda6033ba6945f15a1de",
           "8dad79a281e9ee34cd77721803036c071711b193734412f7f7718e0c0a8cead8")
ORIGIN = "356ab0675a35d19b149ab0126d54175f2eebecd20945b763f1a44f74090d5511"
BRAKE = "e5c3f751c0728def151fb202be5aed94f8ebebf6820bc17995afec5155a6f372"
ATTR, SETTLE = core.attribution, core.old.settle
OLD_RUN, OLD_AUDIT = evaluation.run, evaluation.audit
close = evaluation.close


def lock():
    index = X25/"release/complete.json"
    assert __debug__ and sha(index) == ORIGIN and read(index)["lock"] == parent()
    assert sha(Path(os.environ["GENFP_X24"])/"release/complete.json") == BRAKE
    for seed, h in enumerate(WEIGHTS):
        assert sha(X25/f"fit/global_heads{seed}/e24.pt") == h
    return dict(origin=ORIGIN, brake=BRAKE, weights=list(WEIGHTS),
                precision=sha(X25/"p2_balance_precision.py"), code=sha(ROOT/"p2_retreat.py"),
                gate=sha(ROOT/"p2_retreat_gate.py"), spec=sha(ROOT/(STEM+".md")))


def get(label, seed):
    core.require(label in LABELS and seed in (0, 1), "unregistered condition")
    net, arm, _ = load("global_heads", seed)
    assert arm == "both" and not any(p.requires_grad for p in net.parameters())
    return net, arm, True


def floor(features, targets):
    """Raw dimensionless margins only: current, source and full. No trend or scoring tolerance."""
    return features[..., [0, 2, 3]].amin(-1).masked_fill(~targets, torch.inf).amin(-1)


def intensity(label, low):
    core.require(label in LABELS, "unknown retreat")
    if label == "original":
        return torch.ones_like(low)
    if label == "uniform":
        return torch.zeros_like(low)
    z = ((low-.02)/(H[label[1:]]-.02)).clamp(0., 1.)
    return (1-z).square()*(1+2*z)


def placement(label, s, f, theta, w, score, settle=SETTLE):
    h = s + theta[:, None]*(f-s)
    if label == "uniform":
        return h
    p = settle(s, f, score, theta)
    if label.startswith("A"):
        k = w[:, None]
        # At the endpoints do not introduce a one-ulp displacement through cancellation.
        return torch.where(k == 1, p, torch.where(k == 0, h, h+k*(p-h)))
    return p


def verify(d, flow, label):
    q = torch.stack((d["Q"][:-1], d["q_s"], d["q_f"]))
    low = ((q.abs().amin(0)-flow.min)/flow.scale).masked_fill(~flow.cap, torch.inf).amin(-1)
    close(low, d["low"], 0.)
    w = intensity(label, low)
    assert torch.isfinite(low).all() and ((w >= 0) & (w <= 1)).all()
    close(w, d["w"], 0.)
    close(d["rank"], d["physical"]*(w[..., None] if label.startswith("B") else 1.), 0.)
    s, f, t, p = d["source"], d["full"], d["theta"], d["proposal"]
    h = s+t[..., None]*(f-s)
    if label.startswith("A") or label == "uniform":
        close(p[w == 0], h[w == 0], 0.)
    if label.startswith("B"):
        close(d["raw"][w == 0], d["change"][w == 0], 0.)
    assert (p >= torch.minimum(s, f)-2e-12).all() and (p <= torch.maximum(s, f)+2e-12).all()
    close(p.sum(-1), s.sum(-1), 2e-12)
    return core.ops.tv(p, h)


@contextmanager
def retreat(label):
    """Interpose at exactly two X24 boundaries. The neural head reads the original rank."""
    core.require(label in LABELS, "unknown retreat")
    pending = []

    def attribute(flow, *args):
        assert not pending
        a = ATTR(flow, *args)
        low = floor(a["features"], flow.cap)
        w = intensity(label, low)
        a.update(low=low, w=w, physical=a["rank"])
        if label.startswith("B"):
            a["rank"] = w[:, None]*a["physical"]
            a["raw"] = a["rank"] + a["change"]
        pending.append(a)
        return a

    def settle(s, f, raw, theta):
        a = pending.pop()
        assert a["raw"] is raw and s is a["source"] and f is a["full"]
        return placement(label, s, f, theta, a["w"], raw, SETTLE)

    def validate(net, r, g, *args):
        d, packet, residual = OLD_AUDIT(net, r, g, *args)
        packet.update(w=d["w"], low=d["low"], allocation=verify(d, core.ops.Flow(g), label))
        return d, packet, residual

    with patch.object(core, "attribution", attribute), patch.object(core.old, "settle", settle), \
            patch.object(evaluation, "audit", validate):
        yield
    assert not pending


def signature():
    file = ROOT/"gate.json"
    meta = read(file)
    assert meta["lock"] == lock() and set(meta["results"]) == {"0", "1"}
    return dict(gate=sha(file), lock=meta["lock"])


def run(job):
    label = job[3]
    with checked() as precision, retreat(label):
        name, h = OLD_RUN(job)
    receipt = ROOT/"precision"/(name+".json")
    if not receipt.exists():
        save(receipt, dict(release=h, corrections=precision))
    assert read(receipt)["release"] == h
    return name, h


if __name__ == "__main__":
    (ROOT/"precision").mkdir(exist_ok=True)
    with patch.object(evaluation, "run", run):
        evaluation.evaluate(ROOT, LABELS, signature, get, workers=12)

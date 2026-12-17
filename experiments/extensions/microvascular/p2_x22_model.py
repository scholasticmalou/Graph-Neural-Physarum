"""X22 leaves the X20 forward untouched. Only two parameter blocks receive gradients."""
import os
import sys
from contextlib import contextmanager
from pathlib import Path

BASE = Path(__file__).resolve().parent
X20 = Path(os.environ["GENFP_X20"])
sys.path.insert(0, str(X20))
import p2_x20_eval as original
from p2_x20_model import Direct, torch, batches, sha, read, save, state, stack
from p2_x20_fit import stamp

SPEC = BASE / "GENFP_MICRO_JOINT_READOUT_2026-12-16.md"
TRAIN = BASE / "fit"
OUT = BASE / "release"
FULL = BASE / "fields"


def require(value, label):
    if not value:
        raise ValueError(label)


def lock():
    require(__debug__, "checks must run")
    require(sha(SPEC) == "8cf5fe8369c92511193e80d0f709ac350bcc8fa6f4ec0eebb5c9094d99bdfbc3", "protocol changed")
    proof = original.OUT / "complete.json"
    require(sha(proof) == "a3a19dd493684a1d92c250528340d424e6a95112ae2e619bb1d47148c30761ac", "parent")
    require(read(proof)["lock"] == original.contract(), "X20 contract")
    return dict(spec=sha(SPEC), parent=sha(proof), code=sha(Path(__file__)),
                gate=sha(BASE / "p2_x22_gate.py"), torch=str(torch.__version__))


def blocks(net):
    return tuple(net.head.parameters()), tuple(net.fixed["step"].parameters())


def frozen(net):
    return state({k:v for k,v in net.fixed.state_dict().items() if not k.startswith("step.")})


def audit(net):
    a, b = blocks(net)
    assert [sum(p.numel() for p in block) for block in (a,b)] == [97,225]
    assert sum(p.numel() for p in net.parameters()) == 27861
    allowed = {id(p) for p in (*a,*b)}
    require({id(p) for p in net.parameters() if p.requires_grad} == allowed, "wrong trainable set")
    assert "dose" not in net.fixed


def initialize(seed):
    net = Direct(seed)
    old = original.TRAIN / f"direct{seed}"
    proof = read(old / "done.json")
    assert sha(old / "done.json") == read(original.TRAIN / "sealed.json")["jobs"][old.name]
    assert stamp() == proof["stamp"] and sha(old / "history.json") == proof["history"]
    require(state(net.head.state_dict()) == proof["init"], "not the original quota initializer")
    require(state(net.fixed.state_dict()) == proof["frozen"], "not the original frozen policy")
    net.fixed["step"].requires_grad_(True)
    audit(net)
    return net, read(old / "history.json")


@contextmanager
def capture(net):
    # Keep the same linear forward kernels as X20, including their exact E0 numerics.
    tape = []
    def remember(module, args, output):
        tape.append((args[0], output))
    step = net.fixed["step"]
    hooks = [step[i].register_forward_hook(remember) for i in (0, 2)]
    try:
        yield tape
    finally:
        for h in hooks:
            h.remove()


def clipped(batch):
    flat = torch.cat([v.flatten(1) for v in batch], dim=1)
    norms = flat.norm(dim=1)
    return flat / norms.clamp_min(1.)[:,None], norms


def differentiate(net, r, tape, verify=False):
    a, b = blocks(net)
    loss = r["loss"]
    assert len(tape) == 30 and all(not x[...,1:3].any() for x,_ in tape[::2])
    if verify:
        eye = torch.eye(len(loss), device=loss.device, dtype=loss.dtype)
        oracle = torch.autograd.grad(loss, a+b, eye, is_grads_batched=True, retain_graph=True)
    # Per-sample VJPs of the two linear layers, summed over uses, without dropping
    # downstream feedback. No sample influences any other member of the batch.
    deriv = torch.autograd.grad(loss.sum(), (*r["views"], *(y for _,y in tape)))
    da, outs = deriv[:len(a)], deriv[len(a):]
    db = []
    for k in (0,1):
        x = torch.stack([u.detach() for u,_ in tape[k::2]], dim=1)
        g = torch.stack(outs[k::2], dim=1)
        db.extend((g.transpose(1,2).bmm(x), g.sum(dim=1)))
    if verify:
        for lhs, rhs in zip([*da, *db], oracle, strict=True):
            torch.testing.assert_close(lhs, rhs, atol=1.e-8, rtol=2.e-7)
    assert not db[0][:,:,1:3].any()
    stats = {}
    for tag, params, grads in (("quota",a,da), ("step",b,db)):
        normalized, norm = clipped(grads)
        assert normalized.isfinite().all() and normalized.norm(dim=1).max() <= 1+1.e-10
        avg = normalized.mean(dim=0)
        for p, piece in zip(params, avg.split([p.numel() for p in params]), strict=True):
            p.grad = piece.reshape_as(p).clone()
        stats[tag] = dict(norm=float(avg.norm()), clips=int((norm>1).sum()), peak=float(norm.max()))
    qa, an = clipped(da)
    _, bn = clipped(db)
    hypothetical = qa * (an.clamp_min(1.) / torch.hypot(an,bn).clamp_min(1.))[:,None]
    actual, other = qa.mean(0), hypothetical.mean(0)
    stats["reweighted"] = int((torch.hypot(an,bn).clamp_min(1.) > an.clamp_min(1.)).sum())
    stats["gradient_diff"] = float((actual-other).norm())
    stats["gradient_cos"] = float(torch.nn.functional.cosine_similarity(actual,other,dim=0,eps=1.e-20))
    stats["step_slopes"] = torch.stack(outs[1::2]).squeeze(-1).tolist()
    return stats

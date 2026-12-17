"""X27 gate: synthetic training states only, plus adversarial padding and band endpoints."""
from unittest.mock import patch
import p2_retreat as x
from p2_retreat import (ROOT, LABELS, H, get, core, state, batches, checked, close, floor,
                        intensity, torch, sha, save, lock, retreat, verify)


def geometry(device):
    def v(a):
        return torch.tensor(a, dtype=torch.float64, device=device)
    cap = v([[1, 0, 1], [0, 1, 1]]).bool()
    feat = v([[[.4, -999, .2, .1, -99, 0], [-999]*6, [.7]*6],
              [[-999]*6, [.8, -999, -.01, 0, 0, 0], [.4]*6]])
    close(floor(feat, cap), v([.1, -.01]), 0.)
    close(floor(feat.flip(1), cap.flip(1)), floor(feat, cap), 0.)
    assert torch.isinf(floor(feat, ~torch.ones_like(cap))).all()
    for label in LABELS[2:]:
        b = H[label[1:]]
        z = v([-.1, 0., .02, .01+.5*b, b, 3.]).requires_grad_()
        w = intensity(label, z)
        close(w, v([1., 1., 1., .5, 0., 0.]), 1e-14)
        close(torch.autograd.grad(w.sum(), z)[0], v([0., 0., 0., -1.5/(b-.02), 0., 0.]), 1.e-12)
        s = v([[.1, .2, .3, .4]]*6)
        f = s.flip(1)
        th = v([.7, 1., 0., .4, .8, .5])
        u = v([[3., -4., 1., -.3]]*6)
        c = v([[-1., 2., -1., 2.]]*6)
        p = x.placement(label, s, f, th, w, (w[:, None]*u if label[0] == "B" else u)+c)
        h = s+th[:, None]*(f-s)
        raw = x.SETTLE(s, f, u+c, th)
        close(p[0], raw[0], 0.)
        close(p[1], f[1], 0.)
        close(p[2], s[2], 0.)
        close(core.ops.tv(p, s), th*core.ops.tv(f, s), 2e-12)
        if label[0] == "A":
            close(p[-1], h[-1], 0.)
            close(core.ops.tv(p, h), w*core.ops.tv(raw, h))
        else:
            close(p[-1], x.SETTLE(s, f, c, th)[-1], 0.)
            assert core.ops.tv(p, h)[-1] > .01
    try:
        intensity("B10", z)
    except ValueError:
        return True
    raise AssertionError("unregistered width")


@torch.no_grad()
def check(device, seed):
    _, g, mask = next(batches(seed))
    g, mask = g.to(device), mask.to(device)
    flow = core.ops.Flow(g)
    net = get("original", seed)[0].to(device)
    key = state(net.state_dict())
    reference = core.rollout(net, g, mask, "both", True)
    output, sequences = {}, []
    for label in LABELS:
        calls, writes, seen = [], [], []
        def settle(*args):
            calls.append(1)
            return x_native(*args)
        x_native = x.SETTLE
        def view(module, args):
            seen.append(args[0][..., 49])
        hooks = [net.fixed["base"].core.memory.register_forward_hook(lambda *args: writes.append(1)),
                 net.fixed["coord"].register_forward_pre_hook(view)]
        try:
            with patch.object(x, "SETTLE", settle), retreat(label), checked() as fixes:
                r = core.rollout(net, g, mask, "both", True)
        finally:
            for hook in hooks:
                hook.remove()
        assert len(writes) == len(seen) == 15 and len(calls) == (0 if label == "uniform" else 15)
        d = {**core.ops.compress(r["frames"]), **core.ops.compress(r["actions"])}
        deviation = verify(d, flow, label)
        u = d["physical"]
        close(torch.stack(seen), u/torch.hypot(u, u.new_tensor(10.)))
        for k in ("source", "full", "theta", "credit", "q_s", "q_f", "hidden", "change"):
            close(d[k][0], reference["actions"][0][k], 2.e-10)
        close(d["x"][1:], d["x"][:-1]+d["alpha"][...,None]*(d["proposal"]-d["x"][:-1]), 2.e-12)
        close(d["alpha"], d["original_alpha"], 0.)
        q = d["Q"]
        close(d["executed_preview"], q[:-1]+d["alpha"][...,None]*(d["preview"]-q[:-1]))
        err = ((q[1:].abs()-d["executed_preview"].abs())/flow.scale).masked_fill(~flow.cap, 0.)
        close(err[:-1], d["error"][1:])
        s, f, th = d["source"], d["full"], d["theta"]
        close(core.ops.tv(d["proposal"], s), th*d["B"], 3e-12)
        if label == "original":
            close(d["x"], core.stack(reference, "x", "frames"), 0. if device == "cpu" else 2.e-9)
        else:
            check_p = []
            for a in r["actions"]:
                w = a["w"][:, None]
                h = a["source"]+a["theta"][:, None]*(a["full"]-a["source"])
                if label == "uniform":
                    p = h
                elif label.startswith("A"):
                    p = (1-w)*h+w*x_native(a["source"], a["full"], a["physical"]+a["change"], a["theta"])
                else:
                    p = x_native(a["source"], a["full"], w*a["physical"]+a["change"], a["theta"])
                check_p.append(p)
            close(d["proposal"], torch.stack(check_p), 1.e-12)
        assert key == state(net.state_dict())
        output[label] = dict(net=key, writes=len(writes), settlements=len(calls),
                             discrepancy=deviation.max().item(), ledger=r["info"], corrections=fixes)
        sequences.append(d["x"].cpu())
    return output, torch.stack(sequences)


if __name__ == "__main__":
    torch.set_num_threads(1)
    dest = ROOT/"gate.json"
    assert not dest.exists()
    doc = dict(lock=lock(), gpu=torch.cuda.get_device_name(), results={})
    for device in ("cpu", "cuda"):
        assert geometry(device)
    for seed in (0, 1):
        cpu, a = check("cpu", seed)
        gpu, b = check("cuda", seed)
        torch.testing.assert_close(a, b, atol=1.e-7, rtol=1.e-6)
        doc["results"][str(seed)] = dict(cpu=cpu, cuda=gpu, delta=(a-b).abs().max().item())
        print(seed, doc["results"][str(seed)]["delta"], flush=True)
    assert lock() == doc["lock"]
    save(dest, doc)
    print("PASS", sha(dest))

"""Run as unittest for CPU; run with -m on lab to require both FP64 devices."""

import json
from pathlib import Path
import unittest

import numpy as np
import torch

from experiments.coordination.decision_audit import paired_gains, rate_response, qos, C
from experiments.coordination.policy_c3 import (
    ARMS, Coordinator, Wireless, execute, loss_parts, mv, trajectory,
)


def checks(device):
    dtype = torch.float64
    torch.manual_seed(173170)
    rng = np.random.default_rng(173170)
    arrays = np.stack([dict(paired_gains(rng))[2000] for _ in range(4)])
    h = torch.as_tensor(arrays, device=device, dtype=dtype)
    x = torch.rand(4, 100, device=device, dtype=dtype)
    x[0] = 1
    x[1, ::2] = 0
    scene = Wireless(h)
    obs = scene.observe(x)
    proposal = scene.proposal(x, obs)
    d = proposal[0]
    out = dict(device=device)
    u, f, g = qos(arrays[0], C)
    np.testing.assert_allclose(scene.k[0].cpu().numpy(), np.column_stack([np.eye(C)-f, -g]))
    for r, p, a in zip(obs[1], x, arrays):
        np.testing.assert_allclose(r.cpu().numpy(), rate_response(a, p.cpu().numpy())[0], atol=1e-11)
    z = mv(scene.k, d)
    torch.testing.assert_close(obs[2]+z, scene.observe(x+d)[2])
    w = torch.rand_like(z)
    torch.testing.assert_close((z*w).sum(), (d*mv(scene.k.transpose(1, 2), w)).sum())
    now = scene.price(obs[2], z, False)
    post = scene.price(obs[2], z, True)
    assert torch.equal(now, scene.price(obs[2], -z, False))
    assert torch.equal(now, scene.price(obs[2], 0*z, True))
    assert torch.equal(scene.inputs(x, obs, proposal, now)[..., :9],
                       scene.inputs(x, obs, proposal, post)[..., :9])
    assert torch.equal(scene.inputs(x, obs, proposal, now)[..., 12:],
                       scene.inputs(x, obs, proposal, post)[..., 12:])
    out["feedback_delta"] = float((now-post).abs().max())
    assert out["feedback_delta"] > 1e-5
    model = Coordinator().to(device, dtype)
    out["params"] = sum(p.numel() for p in model.parameters())
    ref = trajectory(h, x, "half", trace=True)[1]
    grad = []
    for arm in ARMS:
        model.zero_grad(set_to_none=True)
        rates, states, _ = trajectory(h, x, arm, model, trace=True)
        assert torch.equal(states, ref)
        loss_parts(rates).sum().backward()
        grad.append(model.read[-1].weight.grad.norm().item())
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    assert min(grad) > 0
    out["initial_readout_grad"] = grad
    borders = x.new_tensor([0., .5, 1.])
    zeros = torch.zeros_like(borders)
    score = zeros.clone().requires_grad_(True)
    move = execute(borders, zeros, score, True)
    torch.testing.assert_close(torch.autograd.grad(move.sum(), score)[0],
                               torch.full_like(score, .5))
    e = 1e-7
    inward = execute(borders, zeros, x.new_tensor([e, e, -e]), True)
    torch.testing.assert_close(inward.abs()/e, torch.full_like(score, .5))
    assert torch.equal(execute(borders, zeros, score-e, False), zeros)
    with torch.no_grad():
        model.read[-1].weight.normal_(0, .035)
    perm = torch.cat([torch.randperm(C), torch.randperm(C)+C]).to(device)
    for arm in ARMS:
        rates, p, dseq = trajectory(h, x, arm, model, trace=True)
        assert p.min() >= -1e-12 and p.max() <= 1+1e-12
        assert p.diff(dim=1).abs().sum(-1).max() <= 10+1e-10
        inactive = dseq == 0
        assert bool((p.diff(dim=1)[inactive] != 0).any()) == arm.endswith("write")
        with torch.no_grad():
            _, pp, _ = trajectory(h[:, perm][:, :, perm], x[:, perm], arm, model, trace=True)
            torch.testing.assert_close(pp, p[:, :, perm], atol=1e-7, rtol=1e-7)
        model.zero_grad(set_to_none=True)
        rates[:, -1].mean().backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
        assert model.memory.weight_hh.grad.norm() > 0
    # Compare a derivative through several decisions against a centered difference.
    inp = torch.full_like(x[:2], .55, requires_grad=True)
    def final_rate(p):
        return trajectory(h[:2], p, "post_write", model, steps=3)[:, -1].mean()
    value = final_rate(inp)
    unit = torch.randn_like(inp)
    tangent = (torch.autograd.grad(value, inp)[0]*unit).sum()
    with torch.no_grad():
        fd = (final_rate(inp+e*unit)-final_rate(inp-e*unit))/(2*e)
        torch.testing.assert_close(tangent, fd, rtol=1e-4, atol=2e-7)
    out["fd_error"] = float(abs(tangent-fd))
    return out


class C3Test(unittest.TestCase):
    def test_cpu(self):
        checks("cpu")


if __name__ == "__main__":
    torch.set_num_threads(1)
    results = [checks(dev) for dev in ("cpu", "cuda")]
    print(json.dumps(results, indent=2))
    Path("gate.json").write_text(json.dumps(results, indent=2))

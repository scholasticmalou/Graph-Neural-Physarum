"""X22: directions, implicit history, VJP, and two distinct clip blocks before training."""
from unittest.mock import patch
from p2_x22_model import (BASE, Direct, original, initialize, audit, capture, differentiate,
                          blocks, lock, frozen, clipped, state, batches, save, stack, torch, sha)
from p2_x20_gate import geometry, check_history, grad


def reject(net):
    p = next(net.fixed["base"].parameters())
    p.requires_grad_(True)
    try:
        audit(net)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted a modified backbone")
    p.requires_grad_(False)
    a = torch.tensor([[1.],[-.4]], dtype=torch.float64)
    b = torch.tensor([[10.],[0.]], dtype=torch.float64)
    assert clipped([a])[0].mean() > 0 and clipped([a,b])[0][:,0].mean() < 0


def check(device, seed):
    _, graph, occ = next(batches(seed))
    g, mask = graph.to(device), occ.to(device)
    ref = Direct(seed).to(device)
    net, old_log = initialize(seed)
    net = net.to(device)
    reject(net)
    audit(net)
    a, b = blocks(net)
    calls = []
    def run(m):
        v = m(g,mask,True)
        calls.append(v["info"]["ledger"]["equilibria"])
        return v
    baseline = run(ref)
    grad(ref, baseline, verify=(device=="cpu"))
    with capture(net) as tape:
        replay = run(net)
    x = stack(baseline, "x", "frames")
    y = stack(replay, "x", "frames")
    if device == "cpu":
        assert torch.equal(x,y)
    torch.testing.assert_close(x,y,rtol=1.e-8,atol=1.e-10)
    assert (stack(replay,"theta") == .5).all()
    torch.testing.assert_close(replay["loss"],baseline["loss"],rtol=1.e-9,atol=1.e-10)
    if device == "cpu":
        torch.testing.assert_close(replay["loss"],y.new_tensor(old_log[0]["losses"]),rtol=1.e-8,atol=1.e-9)
    eta = replay["actions"][0]["eta"]
    first = torch.autograd.grad(replay["ell"][-1].sum(), (eta, tape[1][1]), retain_graph=True)
    assert all(torch.isfinite(v).all() and v.norm()>1.e-12 for v in first)
    slopes = torch.autograd.grad(replay["loss"].sum(), (a[-1],b[-1]), retain_graph=True)
    norms = differentiate(net, replay, tape, verify=True)
    for p,q in zip(a, ref.head.parameters(), strict=True):
        torch.testing.assert_close(p.grad,q.grad,atol=1.e-9,rtol=1.e-7)
    assert not b[0].grad[:,1:3].any()
    assert min(norms[h]["norm"] for h in ("step","quota"))>1.e-12
    assert all(p.grad is None for p in net.parameters() if not p.requires_grad)
    diffs = []
    with torch.no_grad():
        history = check_history(replay,g)
        for p,exact in zip((a[-1], b[-1]), slopes, strict=True):
            before = p.clone()
            p.copy_(before + 1.e-6)
            up = run(net)["loss"].sum()
            p.copy_(before - 1.e-6)
            down = run(net)["loss"].sum()
            p.copy_(before)
            diff = (up-down)/2.e-6
            torch.testing.assert_close(exact.squeeze(), diff, atol=1.e-5, rtol=.002)
            diffs.append([float(exact.item()),float(diff)])
        assert state(net.state_dict()) == state(ref.state_dict())
    frozen0 = frozen(net)
    initial = [state(m.state_dict()) for m in (net.head, net.fixed["step"])]
    torch.optim.AdamW(a+b,lr=.005,weight_decay=.0001).step()
    assert all(state(m.state_dict())!=s for m,s in zip((net.head,net.fixed["step"]),initial))
    assert frozen(net) == frozen0
    # Repeat after the zero-initialized readout has moved: first-layer derivatives now matter.
    net.zero_grad(set_to_none=True)
    with capture(net) as changed:
        post = run(net)
    differentiate(net, post, changed, verify=True)
    assert a[0].grad.norm()>1.e-12 and b[0].grad.norm()>1.e-12
    info = dict(e0=float((x-y).detach().abs().max()), norms=norms, biases=diffs,
                early=[float(v.norm()) for v in first], wrong_point=history, systems=sum(calls))
    print(device,seed,info["e0"],info["biases"],flush=True)
    return info, y.detach().cpu()


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not (BASE / "gate.json").exists()
    record = dict(lock=lock(), checks={}, device=torch.cuda.get_device_name())
    with patch.object(original.old.parent,"projections",side_effect=AssertionError("old E")), \
         patch.object(original.Price,"apply",side_effect=AssertionError("price in forward")):
        for seed in (0,1):
            cpu, x = check("cpu",seed)
            gpu, y = check("cuda",seed)
            torch.testing.assert_close(x,y,rtol=1.e-6,atol=1.e-7)
            record["checks"][str(seed)] = dict(cpu=cpu,cuda=gpu,delta=float((x-y).abs().max()))
    for device in ("cpu","cuda"):
        record[device] = geometry(device)
    save(BASE / "gate.json", record)
    print("PASS",sha(BASE / "gate.json"))

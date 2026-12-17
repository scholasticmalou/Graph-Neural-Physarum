"""Preflight on synthetic training data only. Both policies must replay the locked loop at E0."""
from micro_drive import (HERE, torch, train_data, state, sha, save, ops, core, retreat, run,
                         initialize, pin, batch_plan, TransportPair, drive_features, ARMS, ref_pair)
from collections import Counter


def close(x,y,tol=1e-9):
    torch.testing.assert_close(x,y,atol=tol,rtol=tol)


def geometry(device):
    torch.manual_seed(37)
    x = torch.rand((4, 9), dtype=torch.double, device=device)+.01
    m = torch.ones_like(x,dtype=torch.bool)
    m[:, -1] = False
    q0, q = torch.randn_like(x), torch.randn_like(x)
    q0[0] = q[0]
    q0[1] = 0.
    q0[2] = q[2] = 0.
    pairs = (q,q*2,q0,q0*2)
    a = TransportPair(*pairs)
    z, r = drive_features(a, x, m)
    assert r[:3].eq(0).all() and 0<r[-1]<1 and not z[:, -1].any()
    b = TransportPair(*[-v.flip(1)*3 for v in pairs])
    u, v = drive_features(b, x.flip(1), m.flip(1))
    close(u,z.flip(1)); close(r,v)
    for i in range(len(x)):
        part = TransportPair(*[t[i:i+1] for t in pairs])
        h,k = drive_features(part,x[i:i+1],m[i:i+1])
        close(h,z[i:i+1]);close(k,r[i:i+1])
    assert torch.isfinite(z).all()
    return float(r[-1])


def check(seed, device):
    d, gm, _, _ = train_data()
    ids = torch.tensor(next(batch_plan(seed))["ids"])
    g = gm.slice(ids).to(device)
    d = d.slice(ids).to(device)
    n = ops.flow_boundary(d, ops.solved(d,d.coordinates(),None,core.backbone.start(d)))
    data = {}
    series = []
    net = initialize("split",seed,device)[0]
    with torch.no_grad(), retreat("B04"):
        gold = core.rollout(net,g,None,"both",True)
    for name in ARMS:
        net, layer = initialize(name,seed,device)
        key = state(net.state_dict())
        current = run(net,layer,g,record=True)
        xx = core.stack(current, "x","frames")
        diff = (xx-core.stack(gold, "x", "frames")).abs().max().item()
        assert diff< (1e-8 if device=="cuda" else 1e-13)
        assert not current["peak_change"].any()
        assert current["info"]["extra_rhs"]==120
        y = current["actions"][0]["proposal"]
        later, = torch.autograd.grad(current["ell"][-1].sum(),y,retain_graph=True)
        assert later.isfinite().all() and later.norm()>0.
        current["loss"].mean().backward()
        assert all(p.grad.isfinite().all() for p in layer.parameters())
        norm = float(layer.net[-1].weight.grad.norm())
        assert norm>1e-10 and all(p.grad is None for p in net.parameters())
        series.append(xx.detach().cpu())
        with torch.no_grad():
            layer.net[-1].weight.fill_(.08)
            probe = run(net,layer,g,record=True)
            assert (probe["peak_change"]>0).any()
            assert (xx[1]-probe["frames"][1]["x"]).abs().max()>1e-9
            pure = ops.combine(d,n)
            test = run(net,layer,pure,record=True)
            assert not test["peak_change"].any() and not test["info"]["extra_rhs"]
            with retreat("B04"):
                old = core.rollout(net,pure,None,"both",True)
            close(core.stack(old,"x","frames"),core.stack(test,"x","frames"),1e-8)
        assert state(net.state_dict())==key
        data[name]=dict(weights=key,grad=norm,late=float(later.norm()),diff=diff,info=current["info"])
        print(seed,device,name,norm,diff,flush=True)
    return data,torch.stack(series)


if __name__=="__main__":
    torch.set_num_threads(1)
    proof = pin()
    out = {}
    assert not (HERE/"gate.json").exists()
    for dev in ("cpu","cuda"):
        geometry(dev)
    for seed in (0,1):
        c,x=check(seed,"cpu")
        g,y=check(seed,"cuda")
        close(x,y,1e-7)
        out[seed]=dict(cpu=c,cuda=g,delta=float((x-y).abs().max()))
    assert proof==pin()
    save(HERE/"gate.json",dict(proof=proof,results=out))
    print("PASS",sha(HERE/"gate.json"))

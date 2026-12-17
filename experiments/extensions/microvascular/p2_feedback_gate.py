"""Counterexamples, independent finite differences and original-weight gates for X24."""
from collections import Counter
from dataclasses import replace
from unittest.mock import patch

from p2_feedback_transfer import (BASE, inherited, fingerprint, rollout, old, source, stack,
                                  sha, save, torch, ops, backbone, batches, state, original,
                                  Response, predicted_margin, brake, require, ARMS, validate_bill,
                                  blocks, differentiate, capture)
from p2_x20_gate import geometry


def close(a,b,tol=1.e-8,rel=1.e-8):
    torch.testing.assert_close(a,b,atol=tol,rtol=rel)


def bad(fn):
    try:
        fn()
    except (ValueError,AssertionError):
        return
    raise AssertionError("invalid path accepted")


def mismatch(a,b):
    return (a.detach()-b.detach()).abs().max().item()


def initialize(device,seed):
    _,g,occ = next(batches(seed))
    return g.to(device),occ.to(device)


def rejects():
    bad(lambda: inherited(3))
    bad(lambda: rollout(None,None,None,"invalid"))
    bad(lambda: validate_bill(Counter(),"execution",8))
    bad(lambda: validate_bill(Counter(law=120,factor=120,forward=240),"both",8))


def geometry_response(g,mask):
    x = backbone.start(g)
    flow = ops.Flow(g)
    co = g.coordinates()
    sol = ops.solved(g,co,mask,x)
    book = Counter()
    response = Response(g,mask,flow,co,x,sol,book)
    G = sol["G"]
    z = torch.arange(x.size(1),device=x.device,dtype=x.dtype)[None].expand_as(x)
    v = x*(z.sin()-(x*z.sin()).sum(1,True))
    b = response.pulse(v)
    ell = z.cos()*flow.cap
    local = flow.response(G,b)
    bad(lambda: close(flow.net(local),torch.zeros_like(flow.net(b))))
    d,zero = response.forward(b,torch.zeros_like(b))
    close(zero,torch.zeros_like(d),0.,0.)
    wrong = flow.transpose(G,ell,False)
    bad(lambda: close((wrong*b).sum(1),(ell*d).sum(1)))
    bad(lambda: close((b*response.forward(ell)[0]).sum(1),(ell*d).sum(1)))
    transpose = response.transpose(ell)
    close(transpose,flow.transpose(G,ell,True))
    close((transpose*b).sum(1),(ell*d).sum(1))
    close(flow.net(d),torch.zeros_like(flow.net(b)))
    close(response.forward(d)[0],d)
    assert not b[mask & (co.to_native(x)<30.)].any()
    # Independent reference includes the nominal material transformation and damaged conductance.
    e = 1.e-5
    up,down = [ops.solved(g,co,mask,x+k*v) for k in (e,-e)]
    fd = (up["Q"]-down["Q"])/(2*e)
    close(d,fd,2e-6,2e-6)
    power = (2*sol["dP"]*d-sol["dP"]*b).sum(1)
    dp = (up["dissipation"]-down["dissipation"])/(2*e)
    close(power,dp,2.e-5,1.e-5)
    assert not b[~g.edge_mask].any()
    # Reverse every pipe, then permute the edge axis and occlusion IDs together.
    rev = replace(g,edge_index=g.edge_index.flip(1))
    rr = Response(rev,mask,ops.Flow(rev),co,x,dict(sol,dP=-sol["dP"]),Counter())
    close(rr.forward(rr.pulse(v))[0],-d)
    idx = torch.arange(x.size(1)-1,-1,-1,device=x.device)
    other = ops.reorder(g,idx)
    perm = Response(other,mask[:,idx],ops.Flow(other),other.coordinates(),x[:,idx],
                    dict(G=G[:,idx],dP=sol["dP"][:,idx]),Counter())
    close(perm.forward(perm.pulse(v[:,idx]))[0],d[:,idx])
    # At risk, hold is always feasible. Never shrink a currently unserved case.
    q0 = flow.min + flow.scale*.01
    r = brake(flow,q0,-flow.scale*.04,x.new_ones(len(x)))
    assert (r<1).all()
    close(brake(flow,flow.min*.9,-flow.scale,x.new_ones(len(x))),x.new_ones(len(x)))
    return dict(kcl=flow.net(d).abs().max().item(),local_kcl=flow.net(local).abs().max().item(),
                derivative=mismatch(fd,d), power=mismatch(power,dp),
                transpose=mismatch((transpose*b).sum(1),(ell*d).sum(1)),tests=book)


def check(device,seed):
    g,mask = initialize(device,seed)
    checks = geometry_response(g,mask)
    net = inherited(seed).to(device)
    before = state(net.state_dict())
    with torch.no_grad():
        truth = net(g,mask,True)
        ref = rollout(net,g,mask,"ref",True)
        for group in ("actions","frames"):
            for name in truth[group][0]:
                close(stack(truth,name,group),stack(ref,name,group),0.,0.)
        fields = []
        for arm in ARMS:
            r = ref if arm=="ref" else rollout(net,g,mask,arm,True)
            vals = r["actions"]
            fields.append(stack(r,"x","frames"))
            for name in ("source","full","hidden"):
                close(vals[0][name],truth["actions"][0][name],0.,0.)
            if arm in ("execution","brake"):
                close(vals[0]["proposal"],truth["actions"][0]["proposal"],0.,0.)
            if arm in ("both","proposal","local"):
                bad(lambda: close(vals[0]["q_s"],truth["actions"][0]["q_s"]))
            if arm in ("both","execution","local"):
                a,f = vals[0],r["frames"][0]
                bad(lambda: close(a["preview"],a["executed_preview"]))
                close(a["executed_preview"],f["Q"]+a["alpha"][:,None]*(a["preview"]-f["Q"]))
            checks[arm] = dict(loss=r["loss"].mean().item(),cost=r["info"])
            print(device,seed,arm,checks[arm]["loss"],flush=True)
        assert all(mismatch(z,fields[0])>1e-9 for z in fields[1:5])
    a,b = blocks(net)
    net.head.requires_grad_(True)
    net.fixed["step"].requires_grad_(True)
    with capture(net) as tape:
        r = rollout(net,g,mask,"both")
    early = torch.autograd.grad(r["ell"][-1].sum(), (r["actions"][0]["eta"],tape[1][1]),retain_graph=True)
    assert all(t.isfinite().all() and t.norm()>1.e-12 for t in early)
    exact = torch.autograd.grad(r["loss"].sum(),(a[-1],b[-1]),retain_graph=True)
    norms = differentiate(net,r,tape,verify=True)
    assert all(norms[k]["norm"]>1.e-12 for k in ("quota","step"))
    probes = []
    with torch.no_grad():
        for param,gradient in zip((a[-1],b[-1]),exact,strict=True):
            start = param.clone()
            eps = 1.e-6
            param.copy_(start+eps)
            plus = rollout(net,g,mask,"both")["loss"].sum()
            param.copy_(start-eps)
            minus = rollout(net,g,mask,"both")["loss"].sum()
            param.copy_(start)
            fd = (plus-minus)/(2*eps)
            close(fd,gradient.squeeze(),1.e-5,.002)
            probes.append((fd.item(),gradient.item()))
    assert state(net.state_dict()) == before
    checks.update(weight=before,gradients=norms,fd=probes,early=[u.norm().item() for u in early],
                  physical_systems=(len(ARMS)+1+5)*16*g.batch_size+3*g.batch_size)
    return checks,torch.stack(fields).detach().cpu()


def main():
    torch.set_num_threads(1)
    path = BASE/"gate.json"
    assert not path.exists()
    rejects()
    proof = dict(lock=fingerprint(),device=torch.cuda.get_device_name(),checks={})
    with patch.object(old.parent,"projections",side_effect=AssertionError("old E")), \
         patch.object(original.Price,"apply",side_effect=AssertionError("single price")):
        for seed in (0,1):
            cpu,x = check("cpu",seed)
            gpu,y = check("cuda",seed)
            close(x,y,1.e-7,1.e-6)
            proof["checks"][str(seed)] = dict(cpu=cpu,cuda=gpu,delta=mismatch(x,y))
    for device in ("cpu","cuda"):
        proof[device] = geometry(device)
    save(path,proof)
    print("PASS",sha(path),flush=True)


if __name__=="__main__":
    main()

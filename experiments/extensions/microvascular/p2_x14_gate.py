"""Training panel only. Verify both the displacement contract and the credit chain."""
from p2_x14_model import (ROOT, SPEC, SEAL, Policy, state, batches, ops, sha, save,
                          read, torch, stack, grad, parent, np, Path)


def lock():
    return dict(spec=sha(SPEC),parent=SEAL["lock"],code=sha(ROOT/"p2_x14_model.py"),
                gate=sha(Path(__file__)),torch=str(torch.__version__))


def check_history(r,g):
    flow=ops.Flow(g)
    co=g.coordinates()
    wrong=0.
    assert not r["actions"][0]["error"].any()
    assert not r["actions"][0]["features"][...,1].any()
    for t,(a,b) in enumerate(zip(r["frames"],r["frames"][1:])):
        step=r["actions"][t]
        if t==14:
            break
        x,y=a["x"],b["x"]
        # Independent reconstruction from actual diameter ratio, q and current G.
        delta=ops.nominal(g,co,y)-ops.nominal(g,co,x)
        old=ops.nominal(g,co,x).masked_fill(~flow.edge,1.)
        q=a["Q"]+flow.response(a["G"],delta*a["Q"]/old)
        err=lambda u: ((b["Q"].abs()-u.abs())/flow.scale).masked_fill(~flow.cap,0.)
        seen=r["actions"][t+1]["error"]
        torch.testing.assert_close(seen,err(q),atol=2.e-10,rtol=1.e-8)
        wrong=max(wrong,float((seen-err(step["preview"])).abs().max()))
    assert wrong>1.e-6
    return wrong


def test(device):
    _,g,mask=next(batches(0))
    g,mask=g.to(device),mask.to(device)
    counts=[]
    def run(model,b=g,m=mask,**kw):
        r=model(b,m,True,**kw)
        counts.append(r["info"]["ledger"]["all_systems"])
        return r
    p=Policy("state",0).to(device)
    c=Policy("constant",0).to(device)
    final=lambda r: r["frames"][-1]["x"]
    with torch.no_grad():
        gold=p.direction(g,mask,True)
        counts.append(gold["ledger"]["all_systems"])
        full=run(p,force=1.)
        zero=run(p,force=0.)
        for key in ("Q","P","x","power"):
            assert torch.equal(stack(full,key,"frames"),stack(gold,key,"frames"))
        assert not stack(zero,"move").any()
        assert torch.equal(final(zero),zero["frames"][0]["x"])
        half=run(p)
        assert torch.equal(final(half),final(run(c))) and (stack(half,"alpha")==.5).all()
        wrong=check_history(half,g)
        alive=Policy("state",0).to(device)
        alive.head[-1].weight.copy_(torch.linspace(-.2,.2,16,device=device,dtype=torch.double)[None])
        normal=run(alive)
        order=torch.arange(g.edge_mask.size(1)-1,-1,-1,device=device)
        swapped=ops.reorder(g,order)
        swapped.edge_index.copy_(swapped.edge_index.flip(1))
        other=run(alive,swapped,mask[:,order])
        torch.testing.assert_close(stack(normal,"x","frames"),stack(other,"x","frames")[:,:,order],
                                   rtol=1.e-5,atol=1.e-7)
        assert stack(normal,"alpha").std()>.001
    eps=torch.zeros((),dtype=torch.double,device=device,requires_grad=True)
    r=run(p,last_delta=eps)
    early=torch.autograd.grad(r["ell"][-1].sum(),r["actions"][0]["alpha"],retain_graph=True)[0]
    slope=torch.autograd.grad(r["loss"].sum(),eps,retain_graph=True)[0]
    assert torch.isfinite(early).all() and early.abs().max()>1.e-10
    with torch.no_grad():
        fd=(run(p,last_delta=1.e-5)["loss"].sum()-run(p,last_delta=-1.e-5)["loss"].sum())/2.e-5
        torch.testing.assert_close(slope,fd,rtol=2.e-4,atol=1.e-7)
        assert float(slope.abs())>1.e-9
    checks={}
    for net,vals in [(p,r),(c,run(c)),(alive,run(alive))]:
        measures=grad(net,vals,verify=device=="cpu" and net is alive)
        assert measures["net_norm"]>1.e-9
        assert all(w.grad is None for w in net.direction.parameters())
        checks["active" if net is alive else net.arm]=measures
    return dict(chain=float(early.abs().max()),slope=float(slope),fd=float(fd),wrong=wrong,
                checks=checks,calls=sum(counts),final=final(normal).cpu().tolist())


if __name__=="__main__":
    torch.set_num_threads(1)
    assert not (ROOT/"gate.json").exists()
    result={}
    for dev in ("cpu","cuda"):
        result[dev]=test(dev)
        print(dev,{k:v for k,v in result[dev].items() if k!="final"},flush=True)
    x,y=(np.array(result[d]["final"]) for d in ("cpu","cuda"))
    np.testing.assert_allclose(x,y,rtol=1.e-6,atol=1.e-7)
    save(ROOT/"gate.json",dict(checks=result,delta=float(abs(x-y).max()),lock=lock()))
    print("PASS",sha(ROOT/"gate.json"),flush=True)

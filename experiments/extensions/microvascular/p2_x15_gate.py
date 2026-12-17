"""Training-only gates for the absolute exchange scale."""
from p2_x15_model import (ROOT, SPEC, PARENT, Policy, state, batches, ops, sha, save,
                          torch, stack, grad, old, np, Path, fraction, control)
from p2_x14_gate import check_history


def lock():
    return dict(spec=sha(SPEC),parent=PARENT,code=sha(ROOT/"p2_x15_model.py"),
                gate=sha(Path(__file__)),torch=str(torch.__version__))


def geometry(dev):
    m=torch.tensor([0.,1.e-18,1.e-10,1.e-6,.001,.01,.02,.5,1.],device=dev,
                   dtype=torch.double,requires_grad=True)
    z=torch.zeros_like(m,requires_grad=True)
    b=.01*z.exp()
    a=fraction(m,b)
    y=a*m
    dm,dz=torch.autograd.grad(y.sum(),(m,z))
    u=m/b
    want=1-u.tanh().square()
    torch.testing.assert_close(dm,want,rtol=1.e-10,atol=1.e-13)
    torch.testing.assert_close(dz,y-m*want,rtol=1.e-10,atol=1.e-13)
    assert (a.diff()<=0).all() and a[0]==1 and (a>0).all() and (y<=b+1.e-14).all()
    assert (y.diff()>=0).all()
    assert torch.isfinite(torch.stack((dm,dz,a))).all()
    return float((dm-want).abs().max().detach())


def test(dev):
    _,g,mask=next(batches(0))
    g,mask=g.to(dev),mask.to(dev)
    work=[]
    def run(m,batch=g,occ=mask,**kw):
        r=m(batch,occ,True,**kw)
        work.append(r["info"]["ledger"]["all_systems"])
        return r
    p=Policy("radius",0).to(dev)
    f=Policy("fixed",0).to(dev)
    a=Policy("ratio10",0).to(dev)
    result=dict(derivative=geometry(dev))
    with torch.no_grad():
        gold=p.direction(g,mask,True)
        work.append(gold["ledger"]["all_systems"])
        full=run(p,force=1.)
        zero=run(p,force=0.)
        assert not stack(zero,"move").any()
        for key in ("Q","P","x","power"):
            assert torch.equal(stack(full,key,"frames"),stack(gold,key,"frames"))
        fr=run(f)
        r=run(p)
        previous=run(old.Policy("state",0).to(dev))
        ratio=run(a)
        for key in ("Q","P","x","power"):
            assert torch.equal(stack(fr,key,"frames"),stack(r,key,"frames"))
            assert torch.equal(stack(previous,key,"frames"),stack(ratio,key,"frames"))
        assert not stack(r,"inputs")[...,1:3].any() and (stack(r,"radius")==.01).all()
        assert (stack(ratio,"alpha")==.5).all() and not stack(fr,"inputs").any()
        result["wrong_point"]=check_history(r,g)
        live=Policy("radius",0).to(dev)
        live.head[-1].weight.copy_(torch.linspace(-.1,.1,16,dtype=torch.double,device=dev)[None])
        real=run(live)
        order=torch.arange(g.edge_mask.size(1)-1,-1,-1,device=dev)
        flipped=ops.reorder(g,order)
        flipped.edge_index.copy_(flipped.edge_index.flip(1))
        other=run(live,flipped,mask[:,order])
        torch.testing.assert_close(stack(real,"x","frames"),stack(other,"x","frames")[:,:,order],
                                   rtol=1.e-5,atol=1.e-7)
        assert float(stack(real,"radius").std())>1.e-6
        result["final"]=real["frames"][-1]["x"].cpu().tolist()
    delta=torch.zeros((),dtype=torch.double,device=dev,requires_grad=True)
    r=run(p,last_delta=delta)
    early=torch.autograd.grad(r["ell"][-1].sum(),r["actions"][0]["z"],retain_graph=True)[0]
    slope=torch.autograd.grad(r["loss"].sum(),delta,retain_graph=True)[0]
    assert torch.isfinite(early).all() and early.abs().max()>1.e-10
    with torch.no_grad():
        fd=(run(p,last_delta=1.e-5)["loss"].sum()-run(p,last_delta=-1.e-5)["loss"].sum())/2.e-5
        torch.testing.assert_close(slope,fd,rtol=2.e-4,atol=1.e-7)
        assert abs(float(slope))>1.e-10
    result.update(early=float(early.abs().max()),fd=float(fd),slope=float(slope))
    for m in (p,f,a,live):
        d=grad(m,r if m is p else run(m),verify=(dev=="cpu" and m is live))
        assert d["net_norm"]>1.e-10 and all(v.grad is None for v in m.direction.parameters())
        result["active" if m is live else m.arm]=d
    result["calls"]=sum(work)
    print(dev,{k:v for k,v in result.items() if k!="final"},flush=True)
    return result


if __name__=="__main__":
    torch.set_num_threads(1)
    assert not (ROOT/"gate.json").exists()
    m={dev:test(dev) for dev in ("cpu","cuda")}
    x,y=[np.array(d["final"]) for d in m.values()]
    np.testing.assert_allclose(x,y,atol=1.e-7,rtol=1.e-6)
    save(ROOT/"gate.json",dict(lock=lock(),checks=m,delta=float(abs(x-y).max())))
    print("PASS",sha(ROOT/"gate.json"))

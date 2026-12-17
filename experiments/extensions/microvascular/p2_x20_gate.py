"""Numerical checks on artificial and training inputs only."""
from unittest.mock import patch
from p2_x20_model import (Direct,ROOT,SPEC,PARENT,torch,batches,grad,ops,prior,old,save,sha,Path,
                          stack,np,state,midpoint,Price)
from p2_x14_gate import check_history


def lock():
    return dict(code=sha(ROOT/"p2_x20_model.py"),gate=sha(Path(__file__)),
                parent=PARENT,spec=sha(SPEC),torch=str(torch.__version__))


def geometry(device):
    def vec(x):
        return torch.tensor([x],dtype=torch.double,device=device)
    s=vec([.2,.4,.15,.25])
    f=vec([.3,.15,.35,.2])
    q=vec([4.6,-2.5,1.2,3.7])
    eta=vec([.21]).flatten()
    v=vec([.4,-.5,.8,.1])
    def allocate(s,f,q,a):
        return old.settle(s,f,q,a.sigmoid())
    z=tuple(a.requires_grad_() for a in (s,f,q,eta))
    y=allocate(*z)
    torch.testing.assert_close(allocate(s,f,q+3+2*(f-s).sign(),eta),y,rtol=0,atol=1.e-12)
    torch.testing.assert_close(allocate(f,s,-q,-eta),y,rtol=0,atol=1.e-12)
    assert float((y-(s+eta.sigmoid()*(f-s))).detach().abs().max())>1.e-3
    mu=midpoint(s,f,q,eta.sigmoid())
    other=Price.apply(s,f,q-mu[:,None])[0]
    torch.testing.assert_close(y,other,atol=1.e-12,rtol=0)
    gradients=torch.autograd.grad((y*v).sum(),z)
    checks=torch.autograd.grad((other*v).sum(),z)
    error=[]
    for j in range(4):
        # Both formulations are defined on budget-preserving endpoint changes.
        residual=gradients[j]-checks[j]
        if j<2:
            residual=residual-residual.mean()
        torch.testing.assert_close(residual,torch.zeros_like(residual),rtol=0,atol=1.e-10)
        delta=vec([-.1,.2,.2,-.3]) if j<3 else torch.ones_like(eta)
        def target(eps):
            args=list(z)
            args[j]=z[j]+eps*delta
            return (allocate(*args)*v).sum()
        fd=(target(1.e-6)-target(-1.e-6))/2.e-6
        ad=(gradients[j]*delta).sum()
        torch.testing.assert_close(ad,fd,rtol=1.e-6,atol=1.e-8)
        error.append(float((fd-ad).detach().abs()))
    for end,value in ((s,.1),(s+1.e-10*(f-s),.2),(f,28.),(f,-28.),(f,100.),(f,-100.)):
        args=[a.detach().clone().requires_grad_() for a in (s,end,q,eta*0+value)]
        point=allocate(*args)
        assert (point>=torch.minimum(s,end)-1.e-12).all() and (point<=torch.maximum(s,end)+1.e-12).all()
        assert abs(float(point.detach().sum())-1.)<1.e-12
        assert all(g.isfinite().all() for g in torch.autograd.grad((point*v).sum(),args))
    return error


def test(dev,seed):
    _,g,mask=next(batches(seed))
    g,mask=g.to(dev),mask.to(dev)
    costs=[]
    def run(group=g,occ=mask,**kw):
        r=m(group,occ,True,**kw)
        costs.append(r["info"]["ledger"]["equilibria"])
        return r
    with patch.object(prior,"load",side_effect=AssertionError("old model")), \
            patch.object(old.parent,"projections",side_effect=AssertionError("old E")), \
            patch.object(Price,"apply",side_effect=AssertionError("single price")):
        m=Direct(seed).to(dev)
        saved=state(m.state_dict())
        m.audit_modules()
        delta=torch.zeros((),dtype=torch.double,device=dev,requires_grad=True)
        r=run(bias=delta)
        assert not stack(r,"eta").any() and (stack(r,"theta")==.5).all()
        assert not stack(r,"mu").any() and "origin_theta" not in r["actions"][0]
        early=torch.autograd.grad(r["ell"][-1].sum(),r["actions"][0]["eta"],retain_graph=True)[0].norm()
        slopes=torch.autograd.grad(r["loss"].sum(),[a["eta"] for a in r["actions"]],retain_graph=True)
        slope=torch.autograd.grad(r["loss"].sum(),delta,retain_graph=True)[0]
        assert early>1.e-12 and torch.stack(slopes).isfinite().all()
        norms=grad(m,r,verify=dev=="cpu")
        assert norms["net_norm"]>1.e-10 and not m.head[0].weight.grad.any()
        assert all(p.grad is None for p in m.fixed.parameters())
        res=dict(grad=norms,early=float(early),slope=float(slope),init=state(m.head.state_dict()),
                 slopes=torch.stack(slopes).tolist())
        with torch.no_grad():
            x=stack(r,"x","frames")
            res["wrong_point"]=check_history(r,g)
            order=torch.arange(g.edge_mask.size(1)-1,-1,-1,device=dev)
            shuffled=ops.reorder(g,order)
            shuffled.edge_index.copy_(shuffled.edge_index.flip(1))
            flip=stack(run(group=shuffled,occ=mask[:,order]),"x","frames")[:,:,order]
            torch.testing.assert_close(x,flip,atol=1.e-7,rtol=1.e-6)
            res["flip"]=float((x-flip).abs().max())
            fd=(run(bias=1.e-6)["loss"].sum()-run(bias=-1.e-6)["loss"].sum())/2.e-6
            res["fd"]=float(fd)
            print(dev,seed,"AD vs FD",float(slope),float(fd),flush=True)
            torch.testing.assert_close(slope,fd,atol=1.e-5,rtol=2.e-3)
            res["calls"]=sum(costs)
            assert saved==state(m.state_dict())
    with torch.no_grad():
        s,f,q=[stack(r,k).flatten(0,1) for k in ("source","full","raw")]
        mu=midpoint(s,f,q,stack(r,"theta").flatten())
        check=Price.apply(s,f,q-mu[:,None])[0]
        res["inverse"]=float((check-stack(r,"proposal").flatten(0,1)).abs().max())
        assert res["inverse"]<3.e-12
    return res,x.detach().cpu().numpy()


if __name__=="__main__":
    torch.set_num_threads(1)
    assert not (ROOT/"gate.json").exists()
    output=dict(lock=lock(),checks={})
    for dev in ("cpu","cuda"):
        output["checks"][dev]=geometry(dev)
    for seed in (0,1):
        a,x=test("cpu",seed)
        b,y=test("cuda",seed)
        np.testing.assert_allclose(x,y,rtol=1.e-6,atol=1.e-7)
        output["checks"][str(seed)]=dict(cpu=a,cuda=b,delta=float(abs(x-y).max()))
    save(ROOT/"gate.json",output)
    print("PASS",sha(ROOT/"gate.json"),flush=True)

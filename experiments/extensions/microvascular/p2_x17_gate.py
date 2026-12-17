"""Training-only numerical, initialization and gradient gates."""
from p2_x17_model import (ROOT,SPEC,PARENT,Single,Price,ops,torch,grad,batches,sha,save,
                          stack,np,Path,prior,old,state)
from p2_x14_gate import check_history


def lock():
    return dict(spec=sha(SPEC),parent=PARENT,model=sha(ROOT/"p2_x17_model.py"),
                source=sha(Path(__file__)),torch=str(torch.__version__))


def geometry(dev):
    def vec(x):
        return torch.tensor([x],device=dev,dtype=torch.double)
    s=vec([.25,.25,.25,.25])
    f=vec([.33,.27,.21,.19])
    q=vec([.7,-.25,-.4,1.2])
    side=(f-s).sign()
    def y(x,z,w):
        return Price.apply(x,z,w)[0]
    proposal=y(s,f,q)
    torch.testing.assert_close(y(s,f,q+3.*side),proposal,atol=1.e-13,rtol=0)
    torch.testing.assert_close(y(f,s,-q),proposal,atol=1.e-13,rtol=0)
    theta=lambda x:float(ops.tv(x,s)/ops.tv(f,s))
    opening=[theta(y(s,f,q+a)) for a in (-3.,0.,3.)]
    assert 0<opening[0]<opening[1]<opening[2]<1
    v=vec([.9,.4,-.8,.25])
    p=tuple(t.clone().requires_grad_() for t in (s,f,q))
    g=torch.autograd.grad((y(*p)*v).sum(),p)
    diffs=[]
    for j in range(3):
        direction=vec([.21,-.32,.39,-.28]) if j<2 else vec([.5,.2,-.8,.6])
        def val(e):
            args=[s,f,q]
            args[j]=args[j]+e*direction
            return (y(*args)*v).sum()
        fd=(val(1.e-6)-val(-1.e-6))/2.e-6
        ad=(g[j]*direction).sum()
        torch.testing.assert_close(fd,ad,atol=1.e-8,rtol=1.e-6)
        diffs.append(float((ad-fd).abs()))
    assert abs(float((g[2]*side).sum()))<1.e-12
    for end,logits in [(s,q),(s+1.e-10*(f-s),q),(f,q+80),(f,q-80),
                       (f,q*1000.),(vec([.25,.25,.22,.28]),q)]:
        z=[t.detach().clone().requires_grad_() for t in (s,end,logits)]
        r=y(*z)
        assert torch.isfinite(r).all() and float((r.detach().sum()-1).abs())<2.e-13
        assert (r>=torch.minimum(s,end)-1.e-13).all() and (r<=torch.maximum(s,end)+1.e-13).all()
        if torch.equal(end,s):
            assert torch.equal(r,s)
        assert all(torch.isfinite(u).all() for u in torch.autograd.grad((v*r).sum(),z))
    return dict(opening=opening,errors=diffs)


def e0(net,r):
    acts=r["actions"]
    derivatives=torch.stack(torch.autograd.grad(r["loss"].sum(),[v["logits"] for v in acts],retain_graph=True))
    live=stack(r,"full")!=stack(r,"source")
    common=derivatives.sum(2)
    relative=(derivatives-common[...,None]*live/live.sum(2,True).clamp_min(1)).norm(dim=2)
    early=torch.autograd.grad(r["ell"][-1].sum(),acts[0]["logits"],retain_graph=True)[0].norm()
    assert all(torch.isfinite(x).all() and x.abs().max()>1.e-10 for x in (early,common,relative))
    return dict(early=float(early),common_abs=float(common.abs().mean()),negative=int((common<0).sum()),
                relative=float(relative.mean()),alpha=float(stack(r,"alpha").detach().mean()),
                theta=[float(x) for x in stack(r,"theta").quantile(stack(r,"theta").new_tensor([0.,.5,1.]))])


def gate(dev,seed):
    _,g,mask=next(batches(seed))
    g,mask=g.to(dev),mask.to(dev)
    net=Single(seed).to(dev)
    calls=[]
    def run(group=g,occ=mask,**kw):
        r=net(group,occ,True,**kw)
        calls.append(r["info"]["ledger"]["all_systems"])
        return r
    with torch.no_grad():
        before=state(net.state_dict())
        ref=prior.load("ratio10",seed).to(dev)
        assert torch.equal(net.head["coord"][0].weight[:,:50],ref.direction.coord[0].weight)
        assert not net.head["coord"][0].weight[:,50:].any()
        assert state(ref.direction.base.state_dict())==state(net.base.state_dict())
        assert state(ref.head.state_dict())==state(net.head["step"].state_dict())
        del ref
    delta=torch.zeros((),device=dev,dtype=torch.double,requires_grad=True)
    r=run(last_bias=delta)
    res=e0(net,r)
    slope=torch.autograd.grad(r["loss"].sum(),delta,retain_graph=True)[0]
    res.update(grad=grad(net,r,verify=dev=="cpu"),ad=float(slope))
    assert all(p.grad is None for p in net.base.parameters())
    for k,part in net.head.items():
        value=torch.cat([p.grad.flatten() for p in part.parameters()]).norm()
        assert torch.isfinite(value) and value>1.e-10
        res[k+"_norm"]=float(value)
    assert net.head["coord"][0].weight.grad[:,50:].norm()>1.e-12
    with torch.no_grad():
        res["wrong_point"]=check_history(r,g)
        fd=(run(last_bias=1.e-5)["loss"].sum()-run(last_bias=-1.e-5)["loss"].sum())/2.e-5
        torch.testing.assert_close(fd,slope,rtol=3.e-4,atol=1.e-7)
        res["fd"]=float(fd)
        order=torch.arange(g.edge_mask.size(1)-1,-1,-1,device=dev)
        group=ops.reorder(g,order)
        group.edge_index.copy_(group.edge_index.flip(1))
        changed=run(group,mask[:,order])
        x=stack(r,"x","frames")
        torch.testing.assert_close(x,stack(changed,"x","frames")[:,:,order],atol=1.e-7,rtol=1.e-5)
        assert state(net.state_dict())==before
        res.update(calls=sum(calls),flip=float((x-stack(changed,"x","frames")[:,:,order]).abs().max()))
        print(dev,seed,res,flush=True)
        return res,x.detach().cpu().numpy()


if __name__=="__main__":
    torch.set_num_threads(1)
    assert not (ROOT/"gate.json").exists()
    records={}
    for dev in ("cpu","cuda"):
        records[dev]=geometry(dev)
    for seed in (0,1):
        a,x=gate("cpu",seed)
        b,y=gate("cuda",seed)
        np.testing.assert_allclose(x,y,rtol=1.e-6,atol=1.e-7)
        records[str(seed)]=dict(cpu=a,cuda=b,delta=float(abs(x-y).max()))
    save(ROOT/"gate.json",dict(checks=records,lock=lock()))
    print("PASS",sha(ROOT/"gate.json"))

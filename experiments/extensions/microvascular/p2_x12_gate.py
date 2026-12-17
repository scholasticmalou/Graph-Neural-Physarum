"""Pre-training numerical checks. Only use the training batch and a six-node toy."""
import time
from p2_x12_data import ROOT, SPEC, ARMS, batches, meta, old, ops, read, sha, save, torch, np, Path
from p2_x12_model import Dual, parent, messages, settle, logits
from src.physical_observables import PreparedTopology


def lock():
    return dict(spec=sha(SPEC),inputs=sha(ROOT/"panels.json"),
        programs={name:sha(ROOT/name) for name in
                  ("p2_x12_data.py","p2_x12_model.py","p2_x12_gate.py")})


def derivatives(model,r,verify=False):
    params=[p for p in model.parameters() if p.requires_grad]
    objective=r["loss"]
    if verify:
        check=torch.autograd.grad(objective.sum(),params,retain_graph=True)
    gram=torch.eye(len(objective),device=objective.device,dtype=objective.dtype)
    per=torch.autograd.grad(objective,params,grad_outputs=gram,is_grads_batched=True)
    norms=torch.cat([t.flatten(1) for t in per],1).norm(dim=1)
    assert torch.isfinite(norms).all() and norms.max()>1.e-14
    for j,(p,gs) in enumerate(zip(params,per)):
        if verify:
            torch.testing.assert_close(check[j],gs.sum(0),rtol=1.e-7,atol=1.e-8)
        p.grad=(gs/norms.clamp_min(1.).view(-1,*([1]*p.ndim))).mean(0)
    def size(layer):
        if layer is None:
            return 0.
        return float(sum(v.grad.square().sum() for v in layer.parameters() if v.grad is not None).sqrt())
    return dict(raw=float(norms.max()),clips=int((norms>1.).sum()),
                base=size(model.base) if model.live else 0.,coord=size(model.coord))


def synthetic(device):
    # One terminal at each end, directed path, a zero-flow edge and a padding slot.
    ij=torch.tensor([[[0,1,2,3,4,1,0],[1,2,3,4,5,4,0]]],device=device)
    valid=torch.tensor([[1,1,1,1,1,1,0]],dtype=torch.bool,device=device)
    nodes=torch.ones((1,6),dtype=torch.bool,device=device)
    fixed=torch.tensor([[1,0,0,0,0,1]],dtype=torch.bool,device=device)
    top=PreparedTopology(ij,valid,nodes,fixed,torch.zeros_like(valid))
    q=torch.tensor([[1.,1.,1.,1.,1.,0.,0.]],device=device,dtype=torch.double)
    p=torch.arange(5,-1,-1,device=device,dtype=torch.double)[None]
    v=q.new_zeros((1,7,4))
    v[0,2]=q.new_tensor([1.,.2,-.3,.4])
    a=messages(v,q,p,top,False)
    b=messages(v,q,p,top,True)
    assert not a[0,[0,4,5,6]].any() and not b[0,[5,6]].any()
    torch.testing.assert_close(b[0,0,:4],.5*v[0,2])
    torch.testing.assert_close(b[0,4,4:],.5*v[0,2])
    s=q.new_tensor([[.25,.25,.25,.25]])
    f=q.new_tensor([[.35,.20,.30,.15]])
    u=q.new_tensor([[1.,-.2,.1,.5]])
    t=q.new_tensor([.35])
    x=settle(s,f,u,t)
    torch.testing.assert_close(x,settle(s,f,u+q.new_tensor([[1.,-2.,1.,-2.]]),t))
    for e,ref in ((0,s),(1,f)):
        assert torch.equal(settle(s,f,u,t*0+e),ref)
    assert torch.equal(settle(s,s,u,t),s)
    return float(b[0,0,0])


def test(device):
    _,g,mask=next(batches(0))
    g,mask=g.to(device),mask.to(device)
    ref=Dual("base",0).to(device)
    records=[]
    def run(net,group=g,occ=mask):
        r=net(group,occ,True)
        records.append(r["ledger"])
        return r
    def stack(r,key,history="actions"):
        return torch.stack([a[key] for a in r[history]])
    result=dict(remote=synthetic(device))
    with torch.no_grad():
        gold=parent.rollout(ref.base,ref.dose,"err","sq",g,mask,True)
        records.append(gold["info"]["ledger"])
        for arm in ARMS:
            model=Dual(arm,0).to(device)
            current=run(model)
            for k in ("x","Q","P","power"):
                assert torch.equal(stack(gold,k,"frames"),stack(current,k,"frames"))
            assert torch.equal(stack(gold,"theta"),stack(current,"theta"))
        model.coord[-1].weight.copy_(torch.linspace(-.04,.04,16,dtype=torch.double,device=device)[None])
        ordinary=run(model)
        delta=stack(ordinary,"dist")
        assert delta.max()>1.e-8 and not stack(ordinary,"error")[0].any()
        result["change"]=float(delta.max())
        order=torch.arange(g.edge_mask.size(1)-1,-1,-1,device=device)
        mod=ops.reorder(g,order)
        mod.edge_index.copy_(mod.edge_index.flip(1))
        other=run(model,mod,mask[:,order])
        torch.testing.assert_close(stack(ordinary,"x","frames"),stack(other,"x","frames")[:,:,order],
                                   rtol=1.e-5,atol=1.e-7)
        result["final"]=stack(ordinary,"x","frames")[-1].cpu().numpy().tolist()
    # Finite difference of the last allocation with an edge-varying perturbation.
    def value(size):
        idx=[]
        def adjust(module,inputs,out):
            idx.append(1)
            return out+size*torch.sin(inputs[0][...,:1]) if len(idx)==15 else out
        hook=model.coord[-1].register_forward_hook(adjust)
        try:
            return run(model)
        finally:
            hook.remove()
    eps=torch.zeros((),dtype=torch.double,device=device,requires_grad=True)
    r=value(eps)
    slope=torch.autograd.grad(r["loss"].sum(),eps,retain_graph=True)[0]
    early=torch.autograd.grad(r["ell"][-1].sum(),r["actions"][0]["change"],retain_graph=True)[0]
    assert torch.isfinite(early).all() and early.abs().max()>1.e-12
    with torch.no_grad():
        fd=(value(1.e-5)["loss"].sum()-value(-1.e-5)["loss"].sum())/2.e-5
        torch.testing.assert_close(fd,slope,atol=1.e-7,rtol=1.e-4)
        assert slope.abs()>1.e-11
    result.update(slope=float(slope),finite=float(fd),early=float(early.abs().max()))
    # Use CPU for batched VJPs in production; CUDA also checks the full ordinary chain.
    if device=="cpu":
        result["per_sample"]=derivatives(model,r,True)
        for arm in ARMS:
            net=Dual(arm,0)
            now=time.perf_counter()
            new=run(net)
            gcheck=derivatives(net,new,True)
            assert not net.live or gcheck["base"]>0
            assert net.coord is None or gcheck["coord"]>0
            print(arm,gcheck,time.perf_counter()-now,flush=True)
            result[arm]=gcheck
    else:
        r["loss"].mean().backward()
        for v in model.parameters():
            if v.requires_grad:
                assert v.grad is not None and torch.isfinite(v.grad).all()
    result["equilibria"]=sum(a["all_systems"] for a in records)
    return result


if __name__=="__main__":
    torch.set_num_threads(1)
    path=ROOT/"gate.json"
    assert not path.exists()
    results={dev:test(dev) for dev in ("cpu","cuda")}
    a,b=[np.array(v["final"]) for v in results.values()]
    np.testing.assert_allclose(a,b,atol=1.e-7,rtol=1.e-6)
    save(path,dict(lock=lock(),checks=results,delta=float(abs(a-b).max())))
    print("Passed",sha(path),abs(a-b).max())

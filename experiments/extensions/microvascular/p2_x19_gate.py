"""Only X12 training graphs enter the numerical and calibration checks."""
from contextlib import nullcontext
from unittest.mock import patch
from p2_x19_model import (ROOT,SPEC,PARENT,torch,batches,grad,build,ops,prior,old,
                         save,sha,Path,stack,np,state,midpoint,Price,backbone,ARMS)
from p2_x14_gate import check_history
from p2_x17_gate import geometry
from p2_x12_data import bundle


def lock():
    return dict(code=sha(ROOT/"p2_x19_model.py"),gate=sha(Path(__file__)),
                parent=PARENT,spec=sha(SPEC),torch=str(torch.__version__))


def derivative(dev):
    def v(z):
        return torch.tensor([z],device=dev,dtype=torch.double)
    s=v([.2,.4,.15,.25]); f=v([.3,.15,.35,.2])
    q=v([4.6,-2.5,1.2,3.7])
    t=v([.39]).flatten()
    z=tuple(a.requires_grad_() for a in (s,f,q,t))
    mu=midpoint(*z)
    gradients=torch.autograd.grad(mu.sum(),z)
    error=[]
    for j in range(4):
        delta=v([-.1,.2,.2,-.3]) if j<3 else torch.ones_like(t)
        def target(eps):
            args=list(z)
            args[j]=z[j]+eps*delta
            return midpoint(*args).sum()
        fd=(target(1.e-6)-target(-1.e-6))/2.e-6
        ad=(gradients[j]*delta).sum()
        torch.testing.assert_close(ad,fd,rtol=1.e-6,atol=1.e-8)
        error.append(float((fd-ad).detach().abs()))
    outside=Price.apply(s,f,q-mu[:,None])[0]
    torch.testing.assert_close(outside,old.settle(s,f,q,t),atol=1.e-12,rtol=0)
    return error


@torch.no_grad()
def scale(seed):
    g=bundle("train")[0]["D"]
    co,flow,top=g.coordinates(),ops.Flow(g),ops.topology(g)
    pm=old.passive_mask(g)
    x=backbone.start(g)
    m=build("anchor",seed)
    with old.certified_path_inputs(m.fixed["base"],pm),ops.count() as ledger:
        sol=ops.solved(g,co,None,x)
        s,f,h=ops.propose(m.fixed["base"],g,top,co,x,sol,None)
        a=m.ingredients(g,flow,top,co,x,sol,h,s,f,None,None,pm)
    assert ledger["equilibria"]==ledger["all_systems"]==g.batch_size==64
    assert (a["context"][:,0]>.999).all() and (a["B"]>0).all()
    rows={}
    for arm in ARMS:
        mu=a["mu"] if arm=="anchor" else torch.zeros_like(a["mu"])
        def opening(shift):
            y,_=Price.apply(s,f,a["raw"]+(shift-mu)[:,None])
            return ops.tv(y,s)/a["B"]
        central=opening(0.)
        for name in (.9,.99):
            target=torch.full_like(central,name)
            need=mu-midpoint(s,f,a["raw"],target)
            torch.testing.assert_close(opening(need),target,atol=1.e-9,rtol=0)
            rows[f"{arm}_{int(name*100)}"]=need.tolist()
        rows[arm+"_initial"]=central.tolist()
        rows[arm+"_unit"]=opening(1.).tolist()
        rows[arm+"_slope"]=((opening(.0001)-opening(-.0001))/.0002).tolist()
    rows["count"]=dict(ledger)
    rows["margin"]=a["features"][...,0].masked_fill(~flow.cap,torch.inf).amin(1).tolist()
    return rows


def test(dev,arm,seed):
    _,g,mask=next(batches(seed))
    g,mask=g.to(dev),mask.to(dev)
    m=build(arm,seed).to(dev)
    m.audit_modules()
    saved=state(m.state_dict())
    costs=[]
    def run(net=m,group=g,occ=mask,**kw):
        with (patch.object(old.parent,"projections",side_effect=AssertionError("E used"))
              if arm=="bare" else nullcontext()):
            r=net(group,occ,True,**kw)
        costs.append(r["info"]["ledger"]["equilibria"])
        return r
    bias=torch.zeros((),dtype=torch.double,device=dev,requires_grad=True)
    r=run(bias=bias)
    assert not stack(r,"shift").any()
    assert (not stack(r,"mu").any())==(arm=="bare")
    assert ("origin_theta" in r["actions"][0])==(arm=="anchor")
    first=r["actions"][0]["shift"]
    early=torch.autograd.grad(r["ell"][-1].sum(),first,retain_graph=True)[0].norm()
    slope=torch.autograd.grad(r["loss"].sum(),bias,retain_graph=True)[0]
    assert early>1.e-12
    norms=grad(m,r,verify=dev=="cpu")
    assert norms["net_norm"]>1.e-10 and not m.head[0].weight.grad.any()
    assert all(p.grad is None for p in m.fixed.parameters())
    res=dict(grad=norms,early=float(early),slope=float(slope),init=state(m.head.state_dict()))
    with torch.no_grad():
        x=stack(r,"x","frames")
        res["wrong_point"]=check_history(r,g)
        if arm=="anchor":
            ref=run(prior.load("ratio10",seed).to(dev))
            delta={}
            for k in ("x","power","Q","G","theta","alpha","proposal","error"):
                part="frames" if k in ("x","power","Q","G") else "actions"
                left,right=stack(r,k,part),stack(ref,k,part)
                torch.testing.assert_close(left,right,atol=1.e-8,rtol=1.e-8)
                delta[k]=float((left-right).abs().max())
            assert torch.equal(r["ok"],ref["ok"])
            res["reproduction"]=delta
        else:
            assert not any("dose" in k for k in m.state_dict())
            assert not any(type(layer).__name__=="Coordination" for layer in m.modules())
        order=torch.arange(g.edge_mask.size(1)-1,-1,-1,device=dev)
        shuffled=ops.reorder(g,order)
        shuffled.edge_index.copy_(shuffled.edge_index.flip(1))
        r2=run(group=shuffled,occ=mask[:,order])
        flip=stack(r2,"x","frames")[:,:,order]
        torch.testing.assert_close(x,flip,atol=1.e-7,rtol=1.e-6)
        res["flip"]=float((x-flip).abs().max())
        fd=(run(bias=1.e-6)["loss"].sum()-run(bias=-1.e-6)["loss"].sum())/2.e-6
        res["fd"]=float(fd)
        print(dev,arm,seed,"AD vs FD",float(slope),float(fd),flush=True)
        torch.testing.assert_close(slope,fd,atol=1.e-5,rtol=2.e-3)
        res["calls"]=sum(costs)
        assert saved==state(m.state_dict())
        return res,x.detach().cpu().numpy()


if __name__=="__main__":
    torch.set_num_threads(1)
    assert not (ROOT/"gate.json").exists()
    output=dict(lock=lock(),checks={},scale={})
    for dev in ("cpu","cuda"):
        output["checks"][dev]=dict(geometry=geometry(dev),derivative=derivative(dev))
    for seed in (0,1):
        rows=scale(seed)
        output["scale"][str(seed)]=rows
        for k,v in rows.items():
            if k!="count":
                print(seed,k,np.quantile(v,[0,.5,1]),flush=True)
        for arm in ARMS:
            a,x=test("cpu",arm,seed)
            b,y=test("cuda",arm,seed)
            np.testing.assert_allclose(x,y,rtol=1.e-6,atol=1.e-7)
            output["checks"][arm+str(seed)]=dict(cpu=a,cuda=b,delta=float(abs(x-y).max()))
        assert output["checks"]["bare"+str(seed)]["cpu"]["init"]==output["checks"]["anchor"+str(seed)]["cpu"]["init"]
    save(ROOT/"gate.json",output)
    print("PASS",sha(ROOT/"gate.json"),flush=True)

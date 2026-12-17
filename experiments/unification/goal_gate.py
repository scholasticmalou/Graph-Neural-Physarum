"""U8 paired access/gradient and four-cell checks before training."""
from goal_core import *


def cells(net):
    env=[]
    for bound in ([0.,2.,4.],[2.,0.,4.]):
        def true(t):
            g=np.array([1+t,1-t,1.])
            u=(3+g@bound)/3
            return [float((g*(u-np.array(bound))**2).sum()),float(u)]
        j=np.array([true(v) for v in (-.3,0.,.3)])
        assert np.allclose(j[1],[11,3]) and np.prod(j[2]-j[0])<0
        eqtop=topology(torch.tensor([[[0,0,0],[1,2,3]]]*2),torch.ones(2,3,dtype=torch.bool),
                       torch.ones(2,4,dtype=torch.bool),torch.tensor([[False,True,True,True]]*2))
        p=torch.tensor([[3.]+bound]*2,dtype=torch.float64)
        dp=p[:,:1]-p[:,1:]
        k=torch.ones_like(dp)
        co=MaterialCoordinates(k,k.sum(1),eqtop.edge_mask,1.,.2,3.)
        r=Response(eqtop,k,3*k,3*k,dp)
        z=Field(dp,p)
        j0=p*0
        j0[:,0]=3.
        obj=Objects(False,torch.zeros_like(p,dtype=torch.bool),p,p*0+1.,-1.)
        base=Equilibrium(eqtop,obj,z,r.linear_reference(z,j0),r,eqtop.admissible_closure)
        pair=condition(base,torch.tensor([1.,0.]),j0/30.)
        with torch.no_grad():
            y,h,d=net(pair,co,k/3)
        env.append(dict(bound=bound,truth=j.tolist(),axis={key:(a[:,0]-a[:,1]).tolist()
                    for key,a in (("s",d["s"]),("f",d["f"]),("proposal",d["proposal"]),("y",y))}))
    assert env[0]["truth"][0]==env[1]["truth"][2]
    return env


def differences(d):
    return {k:float((v.chunk(2)[0]-v.chunk(2)[1]).abs().max().detach()) for k,v in d.items()}


def test(seed,device):
    # Keep the reduction order identical within a pair; the T0 gate is bitwise.
    torch.use_deterministic_algorithms(device=="cuda")
    q=make([graph(i,24) for i in range(816000,816004)],[False,True]*2,device=device)
    parent=model(seed,"parent",device)
    eq,p,u=q.solve(q.x)
    assert torch.equal(eq.state.q[:4],eq.state.q[4:])
    assert torch.allclose(eq.response.net(eq.state.q),q.j,atol=1e-10)
    with torch.no_grad():
        y,h,d=parent(eq,q.co,q.x)
    result=dict(seed=seed,device=device)
    if device=="cpu":
        result.update(star=cells(parent))
    with torch.no_grad():
        _,baseline,a=path(q,parent,True)
    gap=differences(a)
    assert max(gap[k] for k in ("s","f","p","hidden","alpha","theta"))<1e-9
    result["before"]=gap
    for kind in ARMS:
        net=model(seed,kind,device)
        params=[p for p in net.parameters() if p.requires_grad]
        assert sum(p.numel() for p in params)==97
        loss,d,first=path(q,net,True)
        maxerr=float((d["x"]-baseline["x"]).detach().abs().max())
        assert maxerr<1e-8,maxerr
        for x in d["x"]:
            q.co.require_feasible(x)
        grad,=torch.autograd.grad(d["gain"][-1].sum(),first["y"],retain_graph=True)
        assert grad.isfinite().all() and grad.norm()>0
        loss.backward()
        assert all(p.grad.isfinite().all() for p in params)
        norm=float(params[-2].grad.norm())
        assert norm>1.e-10
        with torch.no_grad():
            params[-2][:,8:]=.1
            y,h,a=net(eq,q.co,q.x)
            delta=differences({"s":a["s"],"p":a["proposal"],"y":y})
        assert delta["s"]>1e-7 if kind=="early" else delta["s"]<1e-10
        result[kind]=dict(maxerr=maxerr,late=float(grad.norm()),grad=norm,effect=delta)
        print(device,seed,kind,result[kind],flush=True)
    return result


if __name__=="__main__":
    torch.set_num_threads(1)
    pin=proof()
    rows=[test(seed,device) for device in ("cpu","cuda") for seed in (0,1)]
    assert pin==proof()
    save(HERE/"gate.json",dict(lock=pin,rows=rows,torch=torch.__version__,python=sys.version))
    print("PASS",digest(HERE/"gate.json"))

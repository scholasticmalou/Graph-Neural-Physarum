from fields_core import *
from src.genfp_functional import TransportPair


def features(device):
    eq,x,_=star(6,device)
    mask=eq.top.edge_mask
    f=eq.transport
    ref,r=field_coordinates(f,x,mask,"separate")[1:]
    torch.testing.assert_close(r,r*0+5/13)
    raw=[f.flux,f.drop,f.reference_flux,f.reference_drop]
    zs={}
    for arm in COORDINATES:
        z,prior,mix=field_coordinates(f,x,mask,arm)
        torch.testing.assert_close(prior,ref,atol=0,rtol=0)
        torch.testing.assert_close(mix,r,atol=0,rtol=0)
        zs[arm]=z
        for factor in (-1.,.0001,1.e5):
            t=TransportPair(*(factor*t for t in raw))
            altered,_,scale=field_coordinates(t,x,mask,arm)
            torch.testing.assert_close(altered,z)
            torch.testing.assert_close(scale,r)
        pad=lambda a:torch.nn.functional.pad(a,(0,3))
        t=TransportPair(*(pad(v) for v in raw))
        zp,_,_=field_coordinates(t,pad(x),pad(mask),arm)
        torch.testing.assert_close(zp[:,:6],z)
        assert not zp[:,6:].any()
        for fields in ([q*0 for q in raw],[raw[0]*0,raw[1]*0,raw[2],raw[3]],raw):
            vals=[a.detach().clone().requires_grad_(True) for a in fields]
            zz,_,rr=field_coordinates(TransportPair(*vals),x,mask,arm)
            assert zz.isfinite().all() and zz.abs().max()<=1.+1e-12
            grads=torch.autograd.grad(zz.sum()+rr.sum(),vals)
            assert all(g.isfinite().all() for g in grads)
    gaps={k:float((z[0,:2]-z[1,:2]).abs().max()) for k,z in zs.items()}
    assert gaps["separate"]<1.e-12 and min(gaps["shared"],gaps["signed"])>.01
    assert zs["signed"][0,0,0]>0 and zs["signed"][1,0,0]<0
    for size in (3,6):
        eq,x,co=star(size,device)
        b=eq.state.p[:,1:]
        u=[]
        for step in (-.3,.3):
            k=torch.ones_like(b)
            k[:,0]+=step
            k[:,1]-=step
            val=((b*k).sum(1)+(60 if size==6 else 3))/size
            u.append(val)
        target=[109.95,116.25] if size==6 else [2.8,3.2,2.8,3.2]
        torch.testing.assert_close(u[1],b.new_tensor(target))
        assert u[0][0]>u[1][0] and u[0][1]<u[1][1]
    return gaps


def gate(seed,device):
    torch.use_deterministic_algorithms(device=="cuda")
    gaps=features(device)
    pan=make([graph(816000+i,24) for i in range(4)],[True,False]*2,device=device)
    fields=pan.solve(pan.x)[0].transport
    common=field_coordinates(fields,pan.x,pan.top.edge_mask,"shared")[0]
    signed=field_coordinates(fields,pan.x,pan.top.edge_mask,"signed")[0]
    chi,h,f,_=signed.unbind(-1)
    z=(1-EPSILON)*chi
    restored=((1+z)*(h+f)+chi*EPSILON)/(1-z)
    torch.testing.assert_close(restored,common[...,0],rtol=1e-8,atol=1e-10)
    with torch.no_grad():
        gold=goal_core.model(seed,"parent",device)
        _,base,_=path(pan,gold,True)
    info={}
    initial=None
    for name in COORDINATES:
        net=model(seed,name,device)
        params=[p for p in net.parameters() if p.requires_grad]
        assert sum(p.numel() for p in params)==97
        init=torch.cat([p.detach().flatten() for p in params])
        if initial is None:
            initial=init
        assert torch.equal(initial,init)
        loss,data,first=path(pan,net,True)
        diff=float((data["x"]-base["x"]).abs().max().detach())
        assert diff<1.e-9
        for x in data["x"]:
            pan.co.require_feasible(x)
        late,=torch.autograd.grad(data["gain"][-1].sum(),first["y"],retain_graph=True)
        loss.backward()
        assert late.isfinite().all() and late.norm()>0.
        assert all(a.grad.isfinite().all() for a in params)
        assert all(a.grad is None for a in net.parameters() if not a.requires_grad)
        grad=float(params[-2].grad.norm())
        assert grad>1e-9
        info[name]=dict(peak=diff,gradient=grad,late=float(late.norm()))
    print(device,seed,info,gaps,flush=True)
    return dict(seed=seed,device=device,star_gap=gaps,check=info)


if __name__=="__main__":
    torch.set_num_threads(1)
    locked=pin()
    rows=[gate(s,d) for d in ("cpu","cuda") for s in (0,1)]
    assert locked==pin()
    save(HERE/"gate.json",dict(lock=locked,checks=rows,version=torch.__version__,python=sys.version))
    print("PASS",digest(HERE/"gate.json"))

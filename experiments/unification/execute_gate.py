from execute_micro import (torch, HERE, ARMS, stream, init, pin, core, ops, sha, state, save, rollout)
from micro_drive import run
from genfp_execution import _Balance


def geometry(device):
    torch.manual_seed(1613012)
    def vec(x):
        return torch.tensor(x,dtype=torch.float64,device=device)
    x=vec([[.22,.28,.25,.25]])
    p=vec([[.14,.55,.21,.10]])
    k=vec([[1.5,-1.,.72,-.6]])
    y=_Balance.apply(x,p,k)
    close=torch.testing.assert_close
    close(y.sum(1),x.sum(1),atol=1e-12,rtol=0)
    idx=[2,1,3,0]
    close(y[:,idx],_Balance.apply(x[:,idx],p[:,idx],k[:,idx]))
    close(y,_Balance.apply(x,p,k+7*(p-x).sign()))
    for raw in (-3.,0.,4.):
        z=k*0+raw
        close(_Balance.apply(x,p,z), x+z.sigmoid()*(p-x))
    close(_Balance.apply(x,x,k),x)
    assert torch.autograd.gradcheck(_Balance.apply,tuple(t.requires_grad_() for t in (x,p,k)),
                                   eps=1e-6,atol=2e-6,rtol=2e-5)


def check(seed,device):
    _,g,mask=next(stream(seed))
    g=g.to(device)
    if mask is not None:
        mask=mask.to(device)
    out={}
    for name in ARMS:
        actor,adapt,layer=init(name,seed,device)
        with torch.no_grad():
            ref=run(actor,adapt,g,mask,True)
        r=rollout(actor,adapt,layer,g,mask,True)
        a=ops.compress(r["actions"])
        old=ops.compress(ref["frames"])["x"]
        now=ops.compress(r["frames"])["x"]
        peak=(now-old).abs().max().item()
        assert peak<1e-7,peak
        err=(a["credit"].sum(2)-a["mean_before"]).abs().max().item()
        assert err<1e-7,err
        late,=torch.autograd.grad(r["ell"][-1].sum(),r["actions"][0]["y"],retain_graph=True)
        assert late.isfinite().all() and late.norm()>0.
        r["loss"].mean().backward()
        norm=layer.readout[-1].weight.grad.norm().item()
        assert norm>1e-10 and all(torch.isfinite(p.grad).all() for p in layer.parameters())
        assert all(p.grad is None for m in (actor,adapt) for p in m.parameters())
        meta=dict(peak=peak,credit=err,grad=norm,late=float(late.norm()),weights=state(layer.state_dict()))
        with torch.no_grad():
            layer.readout[-1].weight[0].fill_(.1)
            z=rollout(actor,adapt,layer,g,mask,True)
            d=ops.compress(z["frames"])
            v=ops.compress(z["actions"])
            dev=(v["y"]-d["x"][:-1])-(v["proposal"]-d["x"][:-1])*(v["move"]/v["planned"].clamp_min(1e-14))[...,None]
            off=dev.abs().max().item()
            assert off<1e-8 if name=="global" else off>1e-10
            flow=ops.Flow(g)
            e=((d["Q"][1:-1].abs()-v["forecast"][:-1].abs())/flow.scale).masked_fill(~flow.cap,0.)
            torch.testing.assert_close(v["err"][1:],e)
        meta.update(noncollinear=off)
        out[name]=meta
        print(seed,device,name,peak,err,norm,off,flush=True)
    return out


if __name__=="__main__":
    torch.set_num_threads(1)
    proof=pin()
    assert not (HERE/"gate.json").exists()
    d={}
    for dev in ("cpu","cuda"):
        geometry(dev)
        d[dev]={str(i):check(i,dev) for i in (0,1)}
    for i in ("0","1"):
        for name in ARMS:
            assert abs(d["cpu"][i][name]["grad"]-d["cuda"][i][name]["grad"])<1e-6
    assert pin()==proof
    save(HERE/"gate.json",dict(lock=proof,result=d))
    print("PASS",sha(HERE/"gate.json"))

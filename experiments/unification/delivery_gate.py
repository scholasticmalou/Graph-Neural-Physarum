"""Validate the unmodified path and the location of every intervention."""
from delivery_core import *


@torch.no_grad()
def check(seed):
    r,base,ids,err=fixture(24,seed,True,3 if seed==0 else 1)
    cases=[]
    for k in CUTS:
        x,h,old,y,h1=r.saved[k]
        eq,_=r.fields(x,True)
        assert torch.equal(eq.transport.power_weight,r.panel.w)
        for arm in ARMS:
            z,h2,out=r.act(eq,x,h,arm)
            q=r.match(x,y,z)
            if arm=="hidden" and k==2:
                assert torch.equal(y,z)
            if arm in ("common","opposite"):
                assert torch.equal(h1.hidden,h2.hidden)
                assert tv(old["s"],out["s"]).max()>1.e-7
            if arm in ("trend","error"):
                assert torch.equal(old["s"],out["s"]) and torch.equal(old["f"],out["f"])
            assert torch.equal(eq.transport.power_weight,r.panel.w)
            # Replay only the first action with the true readout and no lasting hook.
            same,_,_=r.act(eq,x,h,"base")
            assert torch.equal(y,same)
            assert torch.isfinite(q["reroute"]).all()
            cases.append(dict(cut=k,arm=arm,shift=float(tv(y,z).max()),matched=float(q["reroute"].max())))
    return dict(seed=seed,error=err,cases=cases)


if __name__=="__main__":
    torch.set_num_threads(1)
    p=pin()
    checks=[check(i) for i in (0,1)]
    print(checks)
    assert pin()==p
    save(HERE/"gate.json",dict(pin=p,code=digest(Path(__file__)),checks=checks,torch=torch.__version__,python=sys.version))
    print("PASS",digest(HERE/"gate.json"))

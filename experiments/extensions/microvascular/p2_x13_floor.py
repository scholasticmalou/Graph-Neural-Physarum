"""Post hoc exact minimum motion in the frozen proposal envelope. No solver."""
from p2_x13_replay import (ROOT, FIELDS, COMPACT, read, sha, save, write, packet,
                           signature, torch, np, TV, Path, PANEL)
from p2_x13_account import BILL


def envelope(x,s,f,theta):
    d=f-s
    cap=d.abs()
    h=torch.minimum(cap,((x-s)*d.sign()).clamp_min(0.))
    hp=h.masked_fill(d<=0,0.).sum(-1)
    hn=h.masked_fill(d>=0,0.).sum(-1)
    A,B=TV(x,s),TV(f,s)
    torch.testing.assert_close(A+B-hp-hn,TV(x,f),atol=1.e-12,rtol=0)

    def attain(q):
        y=s.clone()
        for sign,total in ((1,hp),(-1,hn)):
            amount=torch.minimum(q,total)
            # Fill moves back toward x first, then the residual capacities.
            towards=h.masked_fill(sign*d<=0,0.)
            away=(cap-h).masked_fill(sign*d<=0,0.)
            for part,budget in ((towards,amount),(away,q-amount)):
                ratio=(budget/part.sum(-1).clamp_min(1.e-30)).clamp(0.,1.)
                y+=sign*part*ratio.unsqueeze(-1)
        m=A+q-torch.minimum(q,hp)-torch.minimum(q,hn)
        assert (y>=torch.minimum(s,f)-1.e-13).all() and (y<=torch.maximum(s,f)+1.e-13).all()
        assert (y.sum(-1)-x.sum(-1)).abs().max()<2.e-12
        torch.testing.assert_close(TV(y,s),q,atol=2.e-12,rtol=0.)
        torch.testing.assert_close(TV(x,y),m,atol=2.e-12,rtol=0.)
        return m

    fixed=attain(theta*B)
    free=attain(torch.minimum(hp,hn))
    torch.testing.assert_close(free,A-torch.minimum(hp,hn),atol=2.e-12,rtol=0.)
    return dict(fixed=fixed,free=free,Hpos=hp,Hneg=hn)


if __name__=="__main__":
    torch.set_num_threads(1)
    out=ROOT/"floor"
    out.mkdir(exist_ok=True)
    seal=read(COMPACT/"complete.json")
    assert seal["lock"]==signature()
    manifest=dict(source=sha(Path(__file__)),checks=sha(COMPACT/"complete.json"),jobs={})
    for key,digest in seal["jobs"].items():
        path=COMPACT/(key+".json")
        assert sha(path)==digest
        meta=read(path)
        probes=0
        for run in meta["runs"]:
            if run["full"]:
                assert sha(FIELDS/key/(run["tag"]+".npz"))==run["full"]
                probes+=1
        results={}
        with np.load(COMPACT/(key+".npz")) as checks, np.load(BILL/(key+".npz")) as account:
            for side in PANEL:
                z=packet(key,"300_"+side,"x source full theta")
                own=envelope(z["x"][:-1],z["source"],z["full"],z["theta"])
                assert (own["fixed"].numpy()<=account["300_"+side+"/M"]+1.e-12).all()
                results.update({"own_"+side+"/"+k:v for k,v in own.items()})
            x=packet("base"+key[-1],"300_N","x")["x"][:-1]
            with np.load(FIELDS/key/"E_N.npz") as v:
                common=envelope(x,*[torch.from_numpy(v[k+"/x"]) for k in ("s","f")],
                                torch.from_numpy(checks["E_N/theta"]))
            assert (common["fixed"].numpy()<=checks["E_N/M"]+1.e-12).all()
            results.update({"E_N/"+k:v for k,v in common.items()})
        manifest["jobs"][key]=dict(probes=probes,hash=write(out/(key+".npz"),results))
        print(key,"probes verified",probes)
    save(out/"complete.json",manifest)
    print("FLOOR",sha(out/"complete.json"))

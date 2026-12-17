"""Independent action replay on the X4 factor cells. No model evaluation."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from p2_learn_verify import predict,check
from p2_x2_verify import reallocate
from p2_x_verify import nominal
from p2_suffix import X3, GEOM, read, write, sha, lock

ROOT=Path(sys.argv[1])
DEST=Path(sys.argv[2])


def actual(net,arm,uq,fixed,lo,G,q,x,s,f,rebuilt):
    if not uq or len(fixed)!=1:
        return
    def upper(shares):
        return (q*q/G*nominal(x,lo)/nominal(shares,lo)).sum(-1)
    ps,pf=upper(s),upper(f)
    gain=2*(ps-pf)/(ps+pf)
    d=f-s
    theta=predict(arm,net,rebuilt["features"],rebuilt["weight"],gain,.5*abs(d).sum(1))
    if arm=="h":
        y=s+theta[:,None]*d
    else:
        credit=rebuilt["credit"]
        score=np.divide(credit,abs(d),out=np.zeros_like(d),where=d!=0.)
        y=s+reallocate(d.clip(min=0),score,theta,True)-reallocate((-d).clip(min=0),score,theta,True)
    rebuilt.update(x=y,gain=gain,theta=theta)


def verify():
    lock()
    manifest=read(ROOT/"finished.json")
    seal=read(ROOT/"sealed.json")
    assert sha(ROOT/"sealed.json")==manifest["lock"]["seal"]
    with np.load(GEOM) as data:
        geom=dict(data)
    keys=read(X3/"finished.json")["setup"]
    errors={}
    for name,sig in manifest["files"].items():
        path=ROOT/"runs"/name
        assert sha(path)==sig
        with np.load(path) as data:
            meta=json.loads(str(data["meta"]))
            a,s,stage,part=[meta[k] for k in ("arm","seed","stage","split")]
            label=stage+"_"+a
            err=errors.setdefault(label,dict(steps=0))
            if stage=="hist":
                file=X3/f"{a}{s}"/"e24.pt"
                digest=read(X3/"sealed.json")["entries"][a+str(s)]["weights"]
            else:
                file=ROOT/(label+str(s))/"e24.pt"
                digest=seal["runs"][label+str(s)]["weight"]
            assert sha(file)==digest
            net={k:v.numpy() for k,v in torch.load(file,map_location="cpu",weights_only=True).items()}
            bare=part.removeprefix("event_")
            for b,fixed in (("D",[0,1,2,3]),("N",[0]),("M",[0,3])):
                if part!=bare and b!="D":
                    continue
                z={k[2:]:data[k] for k in data.files if k.startswith(b+"_")}
                for j,k in enumerate(meta["keys"]):
                    i=keys[part]["events"][j]["graph_idx"] if part!=bare else j
                    assert keys[bare]["keys"][i]==k
                    n=int(geom[bare+"_nodes"][i].sum())
                    valid=z["valid"][j]
                    u,v=geom[bare+"_edges"][i][:,valid]
                    incidence=(np.eye(n)[u]-np.eye(n)[v]).T
                    lo=geom[bare+"_lo"][i,valid]
                    x,q,G=[z[f][:-1,j,valid] for f in ("x","Q","G")]
                    start,end=[z[f][:,j,valid] for f in ("source","full")]
                    rebuilt=check(net,a,incidence,fixed,lo,z["tgt"][j,valid],geom[bare+"_qmin"][i,valid],
                                  x,z["P"][:-1,j,:n],q,G,start,end)
                    actual(net,a,stage in ("p","pt"),fixed,lo,G,q,x,start,end,rebuilt)
                    for key,value in rebuilt.items():
                        if value is None:
                            continue
                        expected=z[key][:,j]
                        if key=="x":
                            expected=expected[1:]
                        if value.ndim>=2:
                            expected=expected[:,valid]
                        if key=="members":
                            np.testing.assert_array_equal(value,expected)
                        else:
                            err[key]=max(err.get(key,0.),float(abs(expected-value).max()))
                    err["steps"]+=15
    for key,err in errors.items():
        print(key,err["steps"],err["x"],err["theta"],flush=True)
        assert err["steps"]==8130 and err["x"]<1.e-9 and err["theta"]<1.e-9
        assert max(v for k,v in err.items() if k!="steps")<1.e-7
    return errors


if __name__=="__main__":
    errors=verify()
    out=dict(replay=errors,code=sha(Path(__file__)),source=sha(ROOT/"finished.json"),
             seal=sha(ROOT/"sealed.json"),inputs=lock())
    write(DEST/"verified.json",out)

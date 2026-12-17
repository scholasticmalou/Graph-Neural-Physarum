"""U8 post hoc check: rankings on opposing/equal small exchanges. Not a controller."""
from goal_core import *
import csv


def law(item):
    edges,length,anchors,j,_=item
    x=length/length.sum()
    incidence=np.eye(len(j))[edges[:,0]]-np.eye(len(j))[edges[:,1]]
    free=np.ones(len(j),bool)
    free[list(anchors)]=False
    b=incidence[:,free]
    a=incidence[:,anchors[1]]*10.
    kx=length.sum()/length**2
    def solve(v):
        k=kx*v
        m=b.T@(b*k[:,None])
        rhs=b.T@(k*a)
        both=np.linalg.solve(m,np.stack((j[free]-rhs,-rhs),1))
        d,d0=(b@both+a[:,None]).T
        return d,d0,(k*d*d).sum(),both[:,0]@j[free]/j.sum()
    d,d0,p,u=solve(x)
    slope=np.stack((kx*(d0*d0-(d-d0)**2),-kx*d*(d-d0)/j.sum()))
    # The deterministic tangent is independent of policy and objective.
    v=np.cos(np.arange(len(x)))*x
    v-=v.sum()*x
    def values(step):
        return np.array(solve(x+step*v)[2:])
    fd=(values(1.e-5)-values(-1.e-5))/2.e-5
    err=np.max(abs(fd-slope@v)/np.maximum(1.,abs(fd)))
    assert err<1.e-6,err
    i,jj=np.triu_indices(len(x),1)
    difference=(slope[:,i]-slope[:,jj])/np.array([[p],[10.]])
    valid=(abs(difference)>1.e-8).all(0)
    signs=-np.sign(difference)
    conflict=signs[0]!=signs[1]
    return x,p,u,i,jj,signs,valid,conflict,err


def analyze():
    assert digest(HERE/"paired/seal.json")=="2ea8a8b073f8032c455c11c1a20b19de8da535ed1488568bf2b8f2a4deea538c"
    paths=read(HERE/"paired/seal.json")["logs"]
    records=[]
    cache={}
    for name,signature in paths.items():
        dr=HERE/"paired"/name
        assert digest(dr.with_suffix(".json"))==signature
        meta=read(dr.with_suffix(".json"))
        assert digest(dr.with_suffix(".npz"))==meta["raw"]
        arm,n,guard=name.split("_")
        n=int(n)
        with np.load(dr.with_suffix(".npz")) as a:
            states={k:a[k] for k in ("x","power","potential","valid","first_s","first_f","first_p","first_y")}
        for idx in range(32):
            key=(817000 if n==24 else 818000)+idx
            if key not in cache:
                cache[key]=law(graph(key,n))
            x,p,u,i,j,signs,valid,conflict,err=cache[key]
            block,id0=divmod(idx,8)
            rows=[id0,id0+8]
            for pos in rows:
                assert states["valid"][block,0,pos].sum()==len(x)
                np.testing.assert_allclose(states["x"][block,0,pos,:len(x)],x,atol=1.e-12)
                assert max(abs(states["power"][block,0,pos]-p),abs(states["potential"][block,0,pos]-u))<1.e-8
            for level in ("s","f","p","y"):
                val=states["first_"+level][block,0,rows,:len(x)]/x[None]
                dv=val[:,i]-val[:,j]
                predicted=np.where(abs(dv)>1.e-9,np.sign(dv),0.)
                correct=(predicted==signs)
                for label,select in (("opposing",valid&conflict),("same",valid&~conflict)):
                    assert select.any()
                    records.append(dict(arm=arm[:-1],seed=arm[-1],guard=guard,graph=key,n=n,level=level,
                          relation=label,available=int(valid.sum()),count=int(select.sum()),
                          reversed=(predicted[0,select]*predicted[1,select]<0).mean(),
                          dual=correct[:,select].all(0).mean(),energy=correct[0,select].mean(),
                          source=correct[1,select].mean(),fd=err))
    with (HERE/"axes.csv").open("w") as fh:
        w=csv.DictWriter(fh,fieldnames=records[0],lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    print("PASS",len(records),max(r["fd"] for r in records),digest(HERE/"axes.csv"))


if __name__=="__main__":
    analyze()

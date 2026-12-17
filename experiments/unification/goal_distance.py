"""Audit delivered designs on the traveled path; never change the actual rollout."""
from goal_core import *
import csv


def cut(x,dist):
    tv=.5*np.abs(np.diff(x,axis=0)).sum(1)
    length=tv.cumsum()
    if abs(length[-1]-dist)<1e-12:
        return x[-1],15.
    i=np.searchsorted(length,dist)
    prev=length[i-1] if i else 0.
    a=(dist-prev)/tv[i] if tv[i] else 0.
    assert 0<=a<=1.+1.e-10
    y=x[i]+a*(x[i+1]-x[i])
    assert abs(.5*abs(y-x[i]).sum()+prev-dist)<1.e-11
    return y,i+a


def fixture(idx,n,guard):
    ends,l,bc,j,probe=graph(idx,n)
    a=np.eye(n)[ends[:,0]]-np.eye(n)[ends[:,1]]
    free=np.ones(n,bool)
    free[list(bc)]=False
    b=a[:,free]
    boundary=10*a[:,bc[1]]
    def solve(x):
        m=x*l.sum()/l
        assert abs(x.sum()-1)<1.e-9 and m.min()>=.2-1.e-8 and m.max()<=3+1.e-8
        k=m/l
        t=j*0
        t[bc[1]]=10
        t[free]=np.linalg.solve(b.T@(k[:,None]*b),j[free]-b.T@(k*boundary))
        return float(((a@t)**2*k).sum()),float((j@t)/j.sum()),float(t[probe])
    p,u,v=solve(l/l.sum())
    def check(y):
        k,w,h=solve(y)
        return k,w,int(not guard or h<=v+.2+1e-6)
    return l/l.sum(),p,u,check


def compare(label,snapshot,pairs,check,fields):
    a,b=pairs
    budget=min(snapshot[k]["tv"] for k in pairs)
    r=dict(**fields,kind=label,dist=budget)
    for name,k in (("a",a),("b",b)):
        q=snapshot[k]
        y,at=cut(q["x"],budget)
        p,u,ok=check(y)
        if at==15:
            np.testing.assert_allclose([p,u],[q["p"][-1],q["u"][-1]],rtol=1e-9,atol=1e-9)
        r.update({name+"_p":p,name+"_u":u,name+"_ok":ok,name+"_at":at})
    return r


def run():
    dr=HERE/"paired"
    assert digest(dr/"seal.json")=="2ea8a8b073f8032c455c11c1a20b19de8da535ed1488568bf2b8f2a4deea538c"
    rows,tracks=[],[]
    for n in (24,48):
        for guard in (0,1):
            for seed in (0,1):
                files={}
                for arm in ("late","early","parent"):
                    path=dr/f"{arm}{seed}_{n}_{guard}.npz"
                    assert read(path.with_suffix(".json"))["raw"]==digest(path)
                    with np.load(path) as inp:
                        files[arm]={k:inp[k] for k in ("power","x","potential","violation")}
                for i in range(32):
                    graph_id=(817000 if n==24 else 818000)+i
                    x0,p0,u0,check=fixture(graph_id,n,guard)
                    fields=dict(graph=graph_id,seed=seed,guard=guard,n=n)
                    data={}
                    for arm,d in files.items():
                        for off in (0,1):
                            slot=(i//8,slice(None),i%8+off*8)
                            x=d["x"][slot][:,:len(x0)]
                            p,u,gap=[d[k][slot] for k in ("power","potential","violation")]
                            np.testing.assert_allclose(x0,x[0],rtol=0,atol=1.e-12)
                            np.testing.assert_allclose([p0,u0],[p[0],u[0]],rtol=1.e-10)
                            tv=.5*np.abs(np.diff(x,axis=0)).sum(1)
                            data[arm,off]=dict(x=x,tv=tv.sum(),p=p,u=u)
                            for t in range(16):
                                tracks.append(dict(**fields,arm=arm,w=1-off,t=t,p=p[t],u=u[t],gap=gap[t],tv=tv[:t].sum()))
                        rows.append(compare(arm,data,[(arm,0),(arm,1)],check,fields))
                    for off in (0,1):
                        rows.append(compare(("power","source")[off],data,[("early",off),("late",off)],check,fields))
    for k,vals in (("travel",rows),("track",tracks)):
        with (HERE/f"{k}.csv").open("w") as fh:
            w=csv.DictWriter(fh,fieldnames=vals[0],lineterminator="\n")
            w.writeheader()
            w.writerows(vals)
        print(k,len(vals),digest(HERE/f"{k}.csv"))
    assert len(rows)==1280 and len(tracks)==24576
    print("PASS")


if __name__=="__main__":
    run()

"""Post-hoc X25 direction audit, on the frozen archives. No new equilibrium or policy rollout."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv

from p2_adapt import HOME,PANEL,sha,read,save,torch,original
from p2_feedback_transfer import ops,np,old,slope_pair,predicted_margin

PROOF = "356ab0675a35d19b149ab0126d54175f2eebecd20945b763f1a44f74090d5511"
DEST = HOME/"geometry"


def bind(home,arm,seed,tag,side):
    job = arm+str(seed)+"_"+(side if tag==300 else "small")
    label = f"{tag}_{side}"
    receipt = home/f"release/{job}.json"
    proof = read(home/"release/complete.json")
    assert proof["jobs"][job]==sha(receipt)
    field = read(receipt)["fields"][label]
    path = home/f"fields/{job}_{label}.npz"
    assert field["raw"]==sha(path)
    return field,path


@torch.no_grad()
def inspect(task):
    tag,seed=task
    torch.set_num_threads(1)
    summary,rows=[],[]
    with ops.count() as setup:
        graphs,idx=original.prev.get_graphs(tag)
    assert setup["all_systems"]==0
    for side,(graph,_,_) in graphs.items():
        meta,raw=bind(HOME,"global_heads",seed,tag,side)
        assert meta["history"]==idx["keys"] and (side!="event" or meta["events"]==idx["events"])
        with np.load(raw) as z:
            f=z["features"]
            low=np.where(z["tgt"],f[...,[0,2,3]].min(-1),np.inf).min(-1)
            ok=z["ok"]
            win=ok[1:]&(z["power"][1:]/z["power"][:1]<1-1e-8)
            entering=ok[:-1]&~ok[1:]
            for stage,start,end in (("T1",0,1),("T2-15",1,15)):
                band=low[start:end]>.02
                summary.append(dict(batch=tag,side=side,seed=seed,stage=stage,n=band.size,
                   loose=int(band.sum()),out=int(entering[start:end].sum()),
                   loose_out=int((entering[start:end]&band).sum()),
                   losses=int((~win[start:end]).sum()),loose_loss=int((~win[start:end]&band).sum())))
            if side!="D":
                continue
            keys="x G Q P power source full rank change theta alpha proposal"
            d={k:torch.from_numpy(z[k][0]) for k in keys.split()}
            ref=1-z["power"][1]/z["power"][0]
            low0=low[0]
        _,origin=bind(PANEL,"both",seed,tag,side)
        with np.load(origin) as frozen:
            for k in ("source","full","rank","change","x","G","Q","P"):
                np.testing.assert_array_equal(d[k].numpy(),frozen[k][0])
        g,co=graph,graph.coordinates()
        flow=ops.Flow(g)
        s,h,x,q,G=d["source"],d["full"],d["x"],d["Q"],d["G"]
        dp=flow.drop(d["P"])
        p0=(q*dp).sum(1)
        neg,pos=slope_pair(g,None,co.to_native(x),G,x)
        weight=dp.square()/p0[:,None]
        assert (neg==pos).all() and not g.node_inflow[flow.free].any()
        u,c=d["rank"],d["change"]
        theta=d["theta"]
        alpha=d["alpha"][:,None]
        for case,score in [("current",u+c),("u",u),("c",c),("flat",torch.zeros_like(u))]:
            p=old.settle(s,h,score,theta)
            ops.check_mass(p,s,h,theta)
            y=x+alpha*(p-x)
            co.require_feasible(y)
            if case=="current":
                torch.testing.assert_close(p,d["proposal"],atol=2.e-12,rtol=0.)
            if case=="flat":
                torch.testing.assert_close(p,s+theta[:,None]*(h-s),atol=2.e-12,rtol=0.)
            g1=ops.nominal(g,co,y)
            upper=(weight*g1).sum(1)
            lower=p0/(q.square()/g1.masked_fill(~flow.edge,1.)).sum(1)
            assert ((lower<=upper+1e-10)&(lower>0)).all()
            if case=="current":
                truth=1-torch.from_numpy(ref)
                assert ((lower<=truth+1e-9)&(upper>=truth-1e-9)).all()
            def slope(v):
                return (weight*pos*alpha*v).sum(1)
            ds=slope(s-x)
            df=slope(theta[:,None]*(h-s))
            place=slope(p-s-theta[:,None]*(h-s))
            whole=slope(p-x)
            torch.testing.assert_close(whole,ds+df+place,atol=1e-10,rtol=0.)
            for i,key in enumerate(meta["history"]):
                rows.append(dict(seed=seed,batch=tag,j=i,graph=key,case=case,
                                 realized=float(ref[i]),m0=float(low0[i]),theta=float(theta[i]),
                                 alpha=float(alpha[i,0]),s=float(ds[i]),mix=float(df[i]),
                                 place=float(place[i]),slope=float(whole[i]),
                                 upper=float(upper[i]),lower=float(lower[i])))
    return rows,summary


if __name__=="__main__":
    assert sha(HOME/"release/complete.json")==PROOF
    tasks=[(t,i) for t in original.prev.TAGS for i in (0,1)]
    with ProcessPoolExecutor(4) as pool:
        jobs=list(pool.map(inspect,tasks))
    DEST.mkdir(exist_ok=False)
    info=dict(code=sha(Path(__file__)),parent=PROOF,equilibria=0,rhs=0)
    for k,label in enumerate(("directions","regions")):
        data=sum((v[k] for v in jobs),[])
        name=DEST/(label+".csv")
        with name.open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=data[0].keys(),lineterminator="\n")
            w.writeheader()
            w.writerows(data)
        info[label]=sha(name)
    save(DEST/"complete.json",info)
    print(info)

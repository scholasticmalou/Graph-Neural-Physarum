"""Post hoc, uniform T0 only. Re-solve all D/N one-step checks, never write a new history."""
from concurrent.futures import ProcessPoolExecutor
import csv

from p2_adapt_routing import PARENT
from p2_adapt_geometry import HOME,DEST,bind,ops,original,torch,old,np,sha,read,save,Path
from p2_feedback_transfer import predicted_margin


@torch.no_grad()
def run(task):
    torch.set_num_threads(1)
    tag,seed=task
    with ops.count() as setup:
        graphs,info=original.prev.get_graphs(tag)
    assert setup["all_systems"]==0
    result=[]
    with ops.count() as cost:
        for side in ("D","N"):
            g,_,mask=graphs[side]
            assert mask is None
            co,flow=g.coordinates(),ops.Flow(g)
            meta,raw=bind(HOME,"global_heads",seed,tag,side)
            assert meta["history"]==info["keys"]
            with np.load(raw) as z:
                x,s,f,u,c,th,rate=[torch.from_numpy(z[k][0]) for k in
                                  ("x","source","full","rank","change","theta","alpha")]
                p0=z["power"][0]
                y0,q0,p1=z["x"][1],z["Q"][1],z["power"][1]
                margin=np.where(z["tgt"],z["features"][0][...,[0,2,3]].min(-1),np.inf).min(-1)
            for mode,logits in [("current",u+c),("u",u),("c",c),("flat",torch.zeros_like(c))]:
                p=old.settle(s,f,logits,th)
                ops.check_mass(p,s,f,th)
                y=x+rate[:,None]*(p-x)
                actual=ops.solved(g,co,None,y)
                power=actual["dissipation"].numpy()*ops.POWER
                if mode=="current":
                    np.testing.assert_allclose(y.numpy(),y0,atol=2e-12,rtol=0.)
                    np.testing.assert_allclose(actual["Q"].numpy(),q0,atol=1e-9,rtol=1e-9)
                    np.testing.assert_allclose(power,p1,atol=1e-9,rtol=1e-9)
                m=predicted_margin(flow,actual["Q"]).numpy()
                gain=1-power/p0
                assert np.array_equal(actual["cap_feasible"].numpy(),m>=0)
                move=ops.tv(x,y).numpy()
                for i,graph in enumerate(info["keys"]):
                    result.append(dict(batch=tag,side=side,seed=seed,graph=graph,case=mode,j=i,
                            alpha=float(rate[i]),theta=float(th[i]),TV=move[i],margin=m[i],exante=margin[i],
                            gain=gain[i],served=int(m[i]>=0),win=int(m[i]>=0 and gain[i]>1e-8)))
    assert len(result)==cost["equilibria"]==cost["all_systems"]
    return result


if __name__=="__main__":
    assert sha(HOME/"release/complete.json")==PARENT
    doc=read(DEST/"complete.json")
    assert sha(DEST/"directions.csv")==doc["directions"]
    with (DEST/"directions.csv").open() as f:
        check={(int(r["seed"]),r["graph"],r["case"]):r for r in csv.DictReader(f)}
    tasks=[(tag,s) for tag in original.prev.TAGS for s in (0,1)]
    with ProcessPoolExecutor(4) as pool:
        rows=sum(pool.map(run,tasks),[])
    assert len(rows)==1792
    for r in rows:
        if r["side"]=="D":
            rec=check[r["seed"],r["graph"],r["case"]]
            assert float(rec["lower"])-1e-9<=1-r["gain"]<=float(rec["upper"])+1e-9
            assert abs(float(rec["alpha"])-r["alpha"])<1e-12
    out=HOME/"first_check"
    out.mkdir(exist_ok=False)
    with (out/"steps.csv").open("x",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    save(out/"complete.json",dict(source=sha(Path(__file__)),parent=PARENT,
         geometry=sha(DEST/"complete.json"),rows=len(rows),csv=sha(out/"steps.csv")))
    for mode in ("current","u","c","flat"):
        hits={}
        for side in ("D","N"):
            v=[r for r in rows if r["case"]==mode and r["side"]==side]
            hits[side]={(r["graph"],r["seed"]) for r in v if r["win"]}
            print(mode,side,sum(r["served"] for r in v),len(hits[side]),min(r["margin"] for r in v),
                  np.mean([r["gain"] for r in v]))
        print("intersection",len(hits["D"] & hits["N"]))

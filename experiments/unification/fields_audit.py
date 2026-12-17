"""Post hoc interpretation of frozen U10 trajectories. No selection or update."""
from fields_core import *
from fields_eval import load, seal
from goal_axis import law
from goal_distance import cut,fixture
import csv


def write(name,rows):
    fn=HERE/(name+".csv")
    with fn.open("w") as fh:
        w=csv.DictWriter(fh,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(name,len(rows),digest(fn),flush=True)


@torch.no_grad()
def main():
    dr=HERE/"paired"
    assert digest(dr/"complete.json")=="0d6d1267f007b5e30989f40956ed46e196af1d77361c6f8637e7e4b5b0f6e693"
    assert read(dr/"complete.json")["lock"]==seal()
    travel,stages=[],[]
    for n in (24,48):
        for guard in (0,1):
            for seed in (0,1):
                nets={arm:load(arm,seed) for arm in COORDINATES}
                traces={}
                for arm in COORDINATES:
                    name=dr/arm/f"early{seed}_{n}_{guard}.npz"
                    assert digest(name)==read(name.with_suffix(".json"))["raw"]
                    with np.load(name) as packet:
                        traces[arm]={k:packet[k] for k in ("x","power","potential","first_y")}
                for r in range(32):
                    key=(817000 if n==24 else 818000)+r
                    tags=dict(graph=key,seed=seed,n=n,guard=guard)
                    item=graph(key,n)
                    panel=make([item],[guard])
                    eq,p,u=panel.solve(panel.x)
                    x0,p0,u0,check=fixture(key,n,guard)
                    ref,_,_,i,j,truth,valid,conflict,err=law(item)
                    block,slot=divmod(r,8)
                    ids=[slot,slot+8]
                    for arm in COORDINATES:
                        net=nets[arm]
                        y,_,_=net(eq,panel.co,panel.x)
                        final=traces[arm]["first_y"][block,0,ids,:len(x0)]
                        np.testing.assert_allclose(final,y.numpy(),atol=1e-9,rtol=1e-8)
                        a,b,mix=net.drive.parts(eq.transport,panel.x,panel.top.edge_mask)
                        scores={"old":a.numpy(),"new":b.numpy(),"sum":(a+b).numpy(),"action":final/ref[None]}
                        for mode,v in (("same",valid&~conflict),("opposing",valid&conflict)):
                            hits={}
                            for k,z in scores.items():
                                diff=z[:,i]-z[:,j]
                                hit=(diff*truth>1.e-9).all(0)
                                hits[k]=hit[v]
                            stages.append(dict(**tags,arm=arm,relation=mode,count=v.sum(),
                                **{k:z.mean() for k,z in hits.items()},
                                cancelled=(hits["new"]&~hits["sum"]).mean(),
                                recovered=(~hits["new"]&hits["sum"]).mean(),
                                downstream_gain=(~hits["sum"]&hits["action"]).mean(),
                                downstream_loss=(hits["sum"]&~hits["action"]).mean()))
                    for task,k in zip(("power","source"),ids):
                        paths={name:d["x"][block,:,k,:len(x0)] for name,d in traces.items()}
                        for a,b in (("shared","separate"),("signed","separate"),("signed","shared")):
                            for step in (1,15):
                                z=paths[a][:step+1],paths[b][:step+1]
                                limit=min(np.abs(np.diff(q,axis=0)).sum()*.5 for q in z)
                                row=dict(**tags,arm=a,ref=b,step=step,task=task,tv=limit)
                                for label,curve in zip(("a","b"),z):
                                    point,t=cut(curve,limit)
                                    if len(curve)==2 and t==15:
                                        t=1.
                                    power,temperature,ok=check(point)
                                    np.testing.assert_allclose(np.abs(np.diff(curve,axis=0)[:int(t)]).sum()*.5+
                                        np.abs(point-curve[int(t)]).sum()*.5,limit,atol=1e-10)
                                    row.update({label+"_cost":power if task=="power" else temperature,
                                                label+"_ok":ok,label+"_at":t})
                                travel.append(row)
    assert len(stages)==1536 and len(travel)==3072
    write("direction",travel)
    write("stages",stages)


if __name__=="__main__":
    torch.set_num_threads(1)
    main()

"""Matched-origin audit of mixed microvascular transfer after U8 calibration."""
from fields_micro import OUT, U2, core, ops, micro, load, source, seal, csv
from fields_core import *
from goal_distance import cut


def fit_cost(g,co,x):
    co.require_feasible(x)
    s=ops.solved(g,co,None,x)
    return s["dissipation"]*ops.POWER,s["cap_deficit"].amax(1)


@torch.no_grad()
def run(task):
    seed,tag=task
    key=f"local{seed}_M_{tag}"
    dr=OUT/key
    assert digest(dr.with_suffix(".json"))==read(OUT/"complete.json")["files"][key]
    assert digest(dr.with_suffix(".npz"))==read(dr.with_suffix(".json"))["data"]
    ref=U2/"eval"/key
    assert digest(ref.with_suffix(".npz"))==read(ref.with_suffix(".json"))["raw"]
    net=load("separate",seed)
    reference=torch.load(U3/f"local{seed}.pt",weights_only=True,map_location="cpu")
    for name,value in reference.items():
        name=name.replace("drive.net.","drive.prior.net.")
        assert torch.equal(net.state_dict()[name],value)
    for p in net.drive.residual[-1].parameters():
        p.zero_()
    rows=[]
    reports={}
    with np.load(ref.with_suffix(".npz")) as u2,np.load(dr.with_suffix(".npz")) as new:
        for block,g,mask,ids,_ in source(tag):
            assert mask is None
            co=g.coordinates()
            pm=core.old.passive_mask(g)
            x=core.backbone.start(g)
            h=None
            old={k:torch.from_numpy(u2[block+"/"+k]) for k in ("x","Q","power","ok","cap_deficit")}
            delta=dict(x=0.,Q=0.,power=0.)
            with ops.count() as counter:
                for t in range(16):
                    eq=micro(g,x,co,None,pm)
                    j=(eq.state.q*eq.transport.drop).sum(1)*ops.POWER
                    for k,v in (("x",x),("Q",eq.state.q),("power",j)):
                        delta[k]=max(delta[k],float((v-old[k][t]).abs().max()))
                    assert torch.equal((eq.service.margin(eq.state,True)>=0).all(1),old["ok"][t])
                    if t<15:
                        inp=condition(eq,1.,torch.zeros_like(eq.state.p))
                        x,h,_=net(inp,co,x,h)
                        co.require_feasible(x)
            assert delta["x"]<1.e-7 and delta["power"]<1.e-5 and delta["Q"]<1.e-5,delta
            baseline=old["x"]
            base_tv=(baseline[1:]-baseline[:-1]).abs().sum(2)*.5
            with ops.count() as extra:
                for arm in COORDINATES:
                    xx,margin=[torch.from_numpy(new[block+"/"+arm+"/"+k]) for k in ("x","m")]
                    assert torch.equal(xx[0],baseline[0])
                    tv=(xx[1:]-xx[:-1]).abs().sum(2)*.5
                    dist=torch.minimum(tv.sum(0),base_tv.sum(0))
                    mass=torch.minimum(tv[0],base_tv[0])
                    fields=dict(tv=tv.sum(0),tv0=base_tv.sum(0),tv1=tv[0],tv01=base_tv[0],mass=mass,dist=dist,
                                min1=margin[1],min15=margin[-1],start=old["power"][0])
                    for prefix,tr,travel in (("base",baseline,base_tv),("alt",xx,tv)):
                        short=tr[0]+(tr[1]-tr[0])*(mass/travel[0].clamp_min(1.e-16))[:,None]
                        torch.testing.assert_close((short-tr[0]).abs().sum(1)*.5,mass)
                        points,steps=zip(*[cut(tr[:,i].numpy(),float(d)) for i,d in enumerate(dist)])
                        sy=torch.from_numpy(np.array(points))
                        fields[prefix+"_at"]=torch.tensor(steps)
                        for phase,y in (("first",short),("equal",sy),("raw",tr[1]),("end",tr[-1])):
                            j,v=fit_cost(g,co,y)
                            fields[prefix+"_"+phase+"_power"]=j
                            fields[prefix+"_"+phase+"_def"]=v
                            if phase=="end":
                                expected=(margin[-1]>=0) if prefix=="alt" else old["ok"][-1]
                                assert torch.equal(expected,v<=1.e-6)
                    for i,idx in enumerate(ids):
                        fail=torch.where(margin[:,i]<0)[0]
                        rows.append(dict(group=block,graph=idx,arm=arm,seed=seed,i=i,
                            exit=int(fail[0]) if len(fail) else 16,**{k:q[i].item() for k,q in fields.items()}))
            reports[block]=dict(deviation=delta,replayed=dict(counter),offline=dict(extra))
    print(key,len(rows),flush=True)
    return key,rows,reports


if __name__=="__main__":
    torch.set_num_threads(1)
    assert digest(OUT/"complete.json")=="0a48d681b8d1a639afb81ee42cb8e9cf1fc8dbb4d44528168cacd2139051e183"
    with ProcessPoolExecutor(6) as pool:
        values=list(pool.map(run,[(s,t) for t in (150,64,42,"id_24","ood_42") for s in (0,1)]))
    rows=[v for k,bag,_ in values for v in bag]
    assert len(rows)==1200
    with (HERE/"restored.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    save(HERE/"restore.json",dict(code=digest(Path(__file__)),data=digest(HERE/"restored.csv"),
                                   reports={k:v for k,_,v in values}))
    print("PASS",digest(HERE/"restore.json"))

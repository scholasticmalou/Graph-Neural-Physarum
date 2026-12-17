"""One-action comparisons and geometry on the same stored Ratio-10 histories."""
from p2_x16_closed import (ROOT,EPS,archived,lock,old,ops,source,prev,torch,np,Path,sha,read,save,write,
     state,candidates,score,ProcessPoolExecutor,perf_counter)

TARGET=ROOT/"same"
RAW=ROOT/"trials"
FIVE=("s","f","mix","soft","path")
FIELDS="x Q P G power ok source full original theta alpha proposal change hidden credit features error"


def stamp():
    return dict(parent=lock(),program=sha(Path(__file__)))


def best_fraction(x,y,p):
    v,w=y-x,p-x
    den=w.square().sum(1)
    scale=((v*w).sum(1)/den.clamp_min(1.e-30)).clamp(0.,1.)
    residual=(v-scale[:,None]*w).norm(dim=1)/v.norm(dim=1).clamp_min(1.e-14)
    assert (residual<=1+1.e-10).all()
    return scale,residual


def outcomes(frame,flow,victim):
    q=frame["Q"].abs()
    gap=(flow.min-q).masked_fill(~flow.cap,0.).relu()
    slack=((q-flow.min+EPS)/flow.scale).masked_fill(~flow.cap,torch.inf)
    return dict(power=frame["power"],gap=gap.amax(1),bad=(gap>EPS).sum(1),margin=slack.amin(1),
                victim=slack.gather(1,victim[:,None]).squeeze(1))


def audit(net,g,mask,d,steps):
    co=g.coordinates()
    flow=ops.Flow(g)
    top=ops.topology(g)
    pm=old.passive_mask(g)
    w=net.views(g.batch_size)
    direction=net.direction
    out=[]
    snapshots={}
    error=0.
    for t in range(steps):
        x,y=d["x"][t:t+2]
        sol=ops.exact_state(d,t,flow)
        a={k:d[k][t] for k in "source full original theta alpha proposal change hidden credit features error".split()}
        s,f,theta,alpha=a["source"],a["full"],a["theta"],a["alpha"]
        design=[]
        hook=direction.coord.register_forward_pre_hook(lambda m,args:design.append(args[0]))
        try:
            u,c,_=direction.adjustment(top,flow,sol,x,a,pm)
        finally:
            hook.remove()
        torch.testing.assert_close(c,a["change"],rtol=1.e-9,atol=1.e-10)
        soft=old.settle(s,f,u,theta)
        torch.testing.assert_close(soft,a["original"],rtol=0.,atol=2.e-12)
        cand=candidates(s,f,theta,soft,u,c)
        z=design[0].clone()
        stim=z[...,32:36].clone()
        z[...,32:44]=0.
        common=10*direction.coord(z).squeeze(2).tanh().masked_fill(~flow.edge,0.)
        cand["zero"]=old.settle(s,f,u+common,theta)
        for arm in ("mix","soft","path","zero","half"):
            ops.check_mass(cand[arm],s,f,theta if arm!="half" else torch.full_like(theta,.5))
        torch.testing.assert_close(cand["path"],a["proposal"],rtol=0.,atol=2.e-12)
        torch.testing.assert_close(score(net,flow,g,co,sol,x,a,cand["path"],w),alpha,atol=1.e-11,rtol=0)
        move=ops.tv(y,x)
        amount=torch.stack([move]+[ops.tv(cand[k],x) for k in FIVE]).amin(0)
        common_budget=amount
        risk=a["features"][...,[0,2,3]].amin(2).masked_fill(~flow.cap,torch.inf)
        ref=((d["Q"][t+1].abs()-flow.min+EPS)/flow.scale).masked_fill(~flow.cap,torch.inf)
        victim=ref.argmin(1)
        row=dict(alpha=alpha,theta=theta,move=move,same=common_budget,object=victim,
                 risk=risk.amin(1),signal=stim[...,0].amax(1),stem=ops.tv(cand["zero"],soft),
                 change=ops.tv(cand["path"],soft),explicit=ops.tv(cand["zero"],cand["path"]))
        for k in ("half","f","soft","mix","path"):
            best,res=best_fraction(x,y,cand[k])
            row[k+"_fit"]=best
            row[k+"_left"]=res
        assert row["path_left"].max()<1.e-8
        for t0,label in [(t,"pre"),(t+1,"ref")]:
            base=outcomes({k:d[k][t0] for k in ("Q","power")},flow,victim)
            assert torch.equal(base["bad"]==0,d["ok"][t0])
            row.update({label+"_"+k:v for k,v in base.items()})
        for arm,v in cand.items():
            for mode in (("raw","equal","dose") if arm in FIVE else ("raw","dose")):
                if mode=="equal":
                    factor=amount/ops.tv(v,x).clamp_min(1.e-18)
                    assert factor.max()<1.+1.e-10
                    point=x+factor[:,None]*(v-x)
                    torch.testing.assert_close(ops.tv(point,x),amount,atol=3.e-12,rtol=0.)
                elif mode=="dose":
                    point=x+alpha[:,None]*(v-x)
                else:
                    point=v
                label=arm+"_"+mode
                phys=ops.solved(g,co,mask,point)
                torch.testing.assert_close(flow.drop(phys["P"])*phys["G"],phys["Q"],atol=1.e-8,rtol=1.e-9)
                torch.testing.assert_close(flow.net(phys["Q"]),g.node_inflow.masked_fill(~flow.free,0.),
                                           atol=1.e-8,rtol=0.)
                power=phys["dissipation"]*ops.POWER
                if label=="path_dose":
                    error=max(error,float((point-y).abs().max()))
                    torch.testing.assert_close(point,y,rtol=0.,atol=2.e-12)
                    for k in ("P","G","Q"):
                        torch.testing.assert_close(phys[k],d[k][t+1],atol=1.e-8,rtol=1.e-9)
                    torch.testing.assert_close(power,d["power"][t+1],rtol=1.e-9,atol=1.e-10)
                frame=dict(x=point,power=power,**{k:phys[k] for k in ("Q","P","G")})
                snapshots.setdefault(label,[]).append(frame)
                result=outcomes(frame,flow,victim)
                result["tv"]=ops.tv(point,x)
                result["new"]=((phys["Q"].abs()<flow.min-EPS)&(sol["Q"].abs()>=flow.min-EPS)&flow.cap).sum(1)
                if label=="path_dose":
                    assert torch.equal(result["bad"]==0,d["ok"][t+1])
                row.update({label+"_"+k:v for k,v in result.items()})
        out.append(row)
    full={label+"/"+k:v for label,items in snapshots.items() for k,v in ops.compress(items).items()}
    compact=ops.compress(out)
    assert all(v.isfinite().all() for v in (*full.values(),*compact.values()))
    return compact,full,error


@torch.no_grad()
def worker(job):
    tag,side,seed=job
    name=f"{tag}_{side}_{seed}"
    torch.set_num_threads(1)
    path=TARGET/(name+".json")
    if path.exists():
        assert read(path)["lock"]==stamp() and read(path)["hash"]==sha(path.with_suffix(".npz"))
        return name,sha(path)
    net,doc,_=archived(seed)
    panel,info=prev.get_graphs(tag)
    g,_,mask=panel[side]
    block=f"{tag}_{side}"
    meta=doc["fields"][block]
    assert meta["history"]==info["keys"] and (side!="event" or info["events"]==meta["events"])
    src=source.FULL/f"ratio10{seed}"/(block+".npz")
    assert sha(src)==meta["raw"]
    with np.load(src) as z:
        d={k:torch.from_numpy(z[k]) for k in FIELDS.split()}
    steps=1 if side=="D" else 15
    begin=perf_counter()
    # Unlike a 16-state rollout, this audit solves 19 alternatives per state.
    with ops.count() as calls:
        compact,full,err=audit(net,g,mask,d,steps)
    duration=perf_counter()-begin
    assert calls["all_systems"]==calls["equilibria"]==19*g.batch_size*steps
    assert calls["adjoints"]==0 and calls["peak_mass"]<1.e-8 and state(net.state_dict())==doc["full"]
    raw=RAW/(name+".npz")
    np.savez(raw,**{k:v.numpy() for k,v in full.items()})
    save(path,dict(lock=stamp(),source=meta["raw"],weight=doc["full"],steps=steps,graphs=g.batch_size,
        cost=dict(calls),error=err,seconds=duration,raw=sha(raw),
        hash=write(path.with_suffix(".npz"),compact)))
    print(f"done {name} {duration:.2f} {calls['all_systems']}",flush=True)
    return name,sha(path)


if __name__=="__main__":
    torch.set_num_threads(1)
    RAW.mkdir(exist_ok=True)
    TARGET.mkdir(exist_ok=True)
    assert not (TARGET/"complete.json").exists()
    jobs=[(300,s,i) for s in ("event","N") for i in (0,1)]
    jobs.extend((a,"D",i) for a in prev.TAGS for i in (0,1))
    with ProcessPoolExecutor(8) as pool:
        receipts=dict(pool.map(worker,jobs))
    for k,h in receipts.items():
        p=TARGET/(k+".json")
        assert h==sha(p) and sha(p.with_suffix(".npz"))==read(p)["hash"]
        assert sha(RAW/(k+".npz"))==read(p)["raw"]
    save(TARGET/"complete.json",dict(jobs=receipts,lock=stamp()))
    print("SAME",sha(TARGET/"complete.json"),flush=True)

"""One-action evaluations of archived proposals. All outcomes remain read-only."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from p2_x13_account import (ops,parent,packet,model,stamp,compute,settle,TV,ROOT,
    BRANCH,GROUPS,PANEL,torch,np,certified_path_inputs,passive_mask,get_graphs,
    write,sha,save,read,Path,state)

COMPACT=ROOT/"checks"
FIELDS=ROOT/"probes"
STATES="x Q P G power ok qmin tgt"
ACTIONS="source full theta credit original hidden error"
EXTENDED="features q_s q_f change"
TOL=1.e-6


def unpack(d,t,flow):
    sol={k:d[k][t] for k in ("Q","P","G")}
    sol["dP"]=flow.drop(sol["P"])
    sol["dissipation"]=d["power"][t]/ops.POWER
    return sol


def endpoint(g,co,x,h,sol,head):
    head.beta=ops.boundary(g,sol)
    score=3*head(h).squeeze(-1).tanh()
    common=3*head.base(h).squeeze(-1).tanh()
    s=ops.project(x,common.masked_fill(~g.edge_mask,0.),co)
    f=ops.project(x,score.masked_fill(~g.edge_mask,0.),co)
    return TV(x,s),TV(s,f)


def settle_controls(net,g,top,flow,passive,x,sol,a):
    plain=a["original"]
    if net.coord is None:
        return dict(actual=plain)
    items=[]
    hook=net.coord.register_forward_pre_hook(lambda m,args:items.append(args[0]))
    try:
        u,change,_=net.adjustment(top,flow,sol,x,a,passive)
    finally:
        hook.remove()
    if "change" in a:
        torch.testing.assert_close(a["change"],change,rtol=1.e-10,atol=1.e-11)
    design=items[0].clone()
    design[...,32:44]=0.
    common=10*net.coord(design).squeeze(-1).tanh().masked_fill(~g.edge_mask,0.)
    def act(c):
        y=settle(a["source"],a["full"],u+c,a["theta"])
        ops.check_mass(y,a["source"],a["full"],a["theta"])
        return y
    return dict(actual=act(change),off=plain,zero=act(common),contrast=act(change-common))


def trial(y,g,co,mask,flow):
    co.require_feasible(y)
    sol=ops.solve(g,co,y,mask)
    power=sol["dissipation"]*ops.POWER
    assert torch.isfinite(power).all() and (power>0).all()
    torch.testing.assert_close(flow.drop(sol["P"])*sol["G"],sol["Q"],atol=1.e-8,rtol=1.e-10)
    torch.testing.assert_close(flow.net(sol["Q"]),g.node_inflow.masked_fill(~flow.free,0.),rtol=0,atol=1.e-8)
    return dict(x=y,Q=sol["Q"],P=sol["P"],G=sol["G"],power=power)


def pressure(z,flow):
    raw=flow.min-z["Q"].abs()
    m=((TOL-raw)/flow.scale).masked_fill(~flow.cap,torch.inf)
    return m,dict(power=z["power"],margin=m.amin(1),good=(m>=0).all(1),
                  missed=(m<0).sum(1),gap=raw.masked_fill(~flow.cap,0.).relu().amax(1))


def save_fields(path,buckets):
    # Keep complete one-step states on the lab disk. Never feed any of them back.
    values={name+"/"+k:val.detach().numpy() for name,items in buckets.items()
            for k,val in ops.compress(items).items()}
    tmp=path.with_suffix(".part.npz")
    np.savez(tmp,**values)
    tmp.replace(path)
    return sha(path)


def scaled(x,y,mov):
    v=TV(x,y)
    return x+(y-x)*(mov/v.clamp_min(1.e-18))[:,None]


@torch.no_grad()
def replay(arm,seed,side,which,net,control,graphs,folder):
    key=arm+str(seed)
    part="300_"+side
    own=which=="own"
    common=packet(("base" if not own else arm)+str(seed),part,
                  STATES+" "+ACTIONS+" "+EXTENDED)
    on=common if own or arm=="base" else packet(key,part,"x theta source full")
    g,base,occ=graphs[side]
    co,flow,top=g.coordinates(),ops.Flow(g),ops.topology(g)
    pm=passive_mask(g)
    assert torch.equal(flow.cap,common["tgt"]) and torch.equal(flow.min,common["qmin"])
    fields={}
    rows=[]
    prior=prev=h=None
    max_diff=0.
    start_time=perf_counter()
    with certified_path_inputs(net.base,pm),ops.count() as ledger:
        for t in range(15):
            sol=unpack(common,t,flow)
            x=common["x"][t]
            original=common["x"][t+1]
            base_step={k:common[k][t+1] for k in ("x","G","P","Q","power")}
            diag={}
            if own:
                a={k:common[k][t] for k in (ACTIONS+" "+EXTENDED).split()}
                s,f=a["source"],a["full"]
            else:
                s,f,h=ops.propose(net.base,g,top,co,x,sol,h)
                y0,prev,a=parent.decide(net.dose,"err","sq",g,flow,co,x,h,sol,s,f,prev,prior,True)
                a["original"]=y0
                if t<14:
                    prior=parent.realized_preview(flow,g,co,x,original,sol)
                # The local trend and error belong to the common E history.
                torch.testing.assert_close(a["error"],common["error"][t],atol=1.e-10,rtol=1.e-9)
                torch.testing.assert_close(a["features"][...,1],common["features"][t,...,1],atol=1.e-10,rtol=1.e-9)
                left=control.base.core.readout
                right=net.base.core.readout
                old_h=common["hidden"][t]
                diag["A10"],diag["B10"]=endpoint(g,co,x,h,sol,left)
                diag["A01"],diag["B01"]=endpoint(g,co,x,old_h,sol,right)
                diag["A00"]=TV(x,common["source"][t])
                diag["B00"]=TV(common["source"][t],common["full"][t])
                if arm in ("base","f_near","f_path"):
                    torch.testing.assert_close(h,old_h,atol=1.e-10,rtol=1.e-8)
                    torch.testing.assert_close(a["theta"],common["theta"][t],atol=1.e-10,rtol=1.e-8)
            opts=settle_controls(net,g,top,flow,pm,x,sol,a)
            y=opts["actual"]
            if own or arm=="base" or t==0:
                goal=on["x"][t+1]
                max_diff=max(max_diff,float((y-goal).abs().max()))
                torch.testing.assert_close(y,goal,atol=3.e-12,rtol=1.e-10)
                torch.testing.assert_close(s,on["source"][t],atol=3.e-12,rtol=1.e-10)
                torch.testing.assert_close(f,on["full"][t],atol=3.e-12,rtol=1.e-10)
            diag.update(compute(x,s,f,a["theta"],a["original"],y))
            if side=="N":
                opts.update(s=s,f=f)
                if not own:
                    mov=torch.minimum(TV(x,original),TV(x,y))
                    opts.update(matched=scaled(x,y,mov),matched_e=scaled(x,original,mov))
                    for label in ("matched","matched_e"):
                        torch.testing.assert_close(TV(x,opts[label]),mov,atol=3.e-12,rtol=0)
                    diag["common_move"]=mov
            m0,here=pressure(dict(sol,power=common["power"][t]),flow)
            ref,arch=pressure(base_step,flow)
            assert torch.equal(common["ok"][t],here["good"]) and torch.equal(common["ok"][t+1],arch["good"])
            for name,block in (("pre",here),("ref",arch)):
                diag.update({name+"_"+k:v for k,v in block.items()})
            outcomes={}
            for tag,v in opts.items():
                if tag=="actual" and (own or arm=="base"):
                    z=base_step
                else:
                    z=trial(v,g,co,occ,flow)
                    fields.setdefault(tag,[]).append(z)
                margin,metrics=pressure(z,flow)
                outcomes[tag]=margin
                diag.update({tag+"_"+k:vec for k,vec in metrics.items()})
                diag[tag+"_tv"]=TV(v,x)
                diag[tag+"_distance"]=TV(v,y)
                diag[tag+"_new"]=((margin<0)&(m0>=0)).sum(1)
            if side=="N":
                indices=torch.arange(g.batch_size)
                target=ref.argmin(1)
                sm,fm=outcomes["s"],outcomes["f"]
                diag["object"]=target
                diag["pre_obj"]=m0[indices,target]
                diag["s_obj"]=sm[indices,target]
                diag["f_obj"]=fm[indices,target]
                diag["actual_obj"]=outcomes["actual"][indices,target]
                diag["forecast_s"]=a["q_s"].abs()[indices,target]
                diag["forecast_f"]=a["q_f"].abs()[indices,target]
                diag["threshold"]=flow.min[indices,target]-TOL
                diag["both_hurt"]=((sm<0)&(fm<0)).sum(1)
                diag["s_f_same_victim"]=((sm<0)&(fm<0)&(ref<0)).sum(1)
                diag["s_f_fall"]=((sm<m0-1.e-10)&(fm<m0-1.e-10)&(ref<m0-1.e-10)).sum(1)
            rows.append(diag)
    assert ledger["all_systems"]==ledger["equilibria"]==len(fields)*15*g.batch_size
    elapsed=perf_counter()-start_time
    result=ops.compress(rows)
    assert all(z.isfinite().all() for z in result.values())
    name=which+"_"+side
    return dict(tag=name,n=g.batch_size,motion=max_diff,elapsed=elapsed,cost=dict(ledger),
                full=save_fields(folder/(name+".npz"),fields) if fields else ""),result


def signature():
    return dict(source=sha(Path(__file__)),parent=stamp())


@torch.no_grad()
def worker(job):
    torch.set_num_threads(1)
    arm,seed=job
    key=arm+str(seed)
    folder=FIELDS/key
    folder.mkdir(exist_ok=True)
    target=COMPACT/(key+".npz")
    receipt=target.with_suffix(".json")
    if receipt.exists():
        assert read(receipt)["lock"]==signature() and sha(target)==read(receipt)["hash"]
        return key,sha(receipt)
    net=model(arm,seed)
    reference=model("base",seed)
    before=state(net.state_dict())
    graphs,meta=get_graphs(300)
    collection={}
    runs=[]
    for label in PANEL:
        for src in ("E","own"):
            if src=="own" and (arm=="base" or (arm=="live" and label!="N")):
                continue
            report,results=replay(arm,seed,label,src,net,reference,graphs,folder)
            collection.update({report["tag"]+"/"+k:v for k,v in results.items()})
            runs.append(report)
            print(key,label,src,report["cost"],flush=True)
    assert state(net.state_dict())==before
    save(receipt,dict(lock=signature(),key=key,weight=before,runs=runs,hash=write(target,collection)))
    return key,sha(receipt)


if __name__=="__main__":
    torch.set_num_threads(1)
    COMPACT.mkdir(exist_ok=True)
    FIELDS.mkdir(exist_ok=True)
    assert not (COMPACT/"complete.json").exists()
    jobs=[(a,s) for a in GROUPS for s in (0,1)]
    with ProcessPoolExecutor(4) as pool:
        results=dict(pool.map(worker,jobs))
    for k,digest in results.items():
        file=COMPACT/(k+".json")
        assert sha(file)==digest and read(file)["hash"]==sha(file.with_suffix(".npz"))
    save(COMPACT/"complete.json",dict(lock=signature(),jobs=results))
    print("CHECKS",sha(COMPACT/"complete.json"))

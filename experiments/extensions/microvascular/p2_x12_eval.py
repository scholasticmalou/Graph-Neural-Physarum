"""Evaluate locked E24 states and matched full-trajectory references. No selection."""
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor

from p2_x12_data import ROOT, ARMS, SIZES, OUT, X11, panel, bundle, event_data, ops, write, torch, np, sha, read, save, Path, state
from p2_x12_model import Dual, settle
from p2_x12_fit import stamp, load, TRAIN
from p2_passive import passive_mask
from p2_coordination_eval import compact

FULL=ROOT/"fields"
DEST=ROOT/"release"
TAGS=("id_24","ood_42",*SIZES)
GROUPS=("base",*ARMS)


def lock():
    seal=read(TRAIN/"sealed.json")
    assert seal["lock"]==stamp() and len(seal["records"])==10
    for key,digest in seal["records"].items():
        assert sha(TRAIN/key/"done.json")==digest
    return dict(seal=sha(TRAIN/"sealed.json"),code=sha(Path(__file__)),panels=sha(ROOT/"panels.json"))


def get_graphs(tag):
    graphs,info=bundle(tag) if isinstance(tag,int) else panel(tag)
    event,mask,index=event_data(graphs["D"],info)
    return dict(D=(graphs["D"],graphs["D"],None),N=(graphs["N"],graphs["D"],None),
                event=(event,event,mask)),info


def intervention(net,g,r):
    flow,top=ops.Flow(g),ops.topology(g)
    passive=passive_mask(g)
    out=[]
    for a,frame,end in zip(r["actions"],r["frames"][:-1],r["frames"][1:],strict=True):
        x=frame["x"]
        s,f=a["source"],a["full"]
        z=a["original"]
        y=end["x"]
        box=f-s
        diff=(y-z).abs()
        inc=(box>0).to(x)
        dec=(box<0).to(x)
        theta=a["theta"]
        rank_only=ops.allocate(s,f,a["credit"],theta,True)
        torch.testing.assert_close(rank_only,z,rtol=0.,atol=1.e-12)
        B=a["B"]
        assert (a["dist"]<=2*torch.minimum(theta,1-theta)*B+1.e-11).all()
        active=a["features"][...,0]
        tol=flow.cap&(active<.02)
        change_near=torch.zeros_like(theta)
        shift=torch.zeros_like(theta)
        if net.coord is not None:
            sol=dict(frame,dP=flow.drop(frame["P"]))
            u,c,msg=net.adjustment(top,flow,sol,x,a,passive,False)
            control=settle(s,f,u+c,theta)
            change_near=ops.tv(control,y)
            shift=(msg-a["message"]).abs().amax((1,2))
            if not net.path:
                assert change_near.max()<1.e-12
        out.append(dict(dist=a["dist"],up=.5*(diff*inc).sum(1),down=.5*(diff*dec).sum(1),
                        near=change_near,signal=shift,on=tol.sum(1),motion=ops.tv(y,x),
                        ordinary=ops.tv(z,x),neff=1/a["weight"].square().sum(1),
                        direct=a["change"].abs().amax(1),base_y=z))
    return ops.compress(out)


def task_stats(r,net,g,base,mask,side):
    r["ok"]=r["margin"]>=0
    d,aux,residual=compact(r,net.base,net.dose,"err","sq",g,base,mask,side)
    assert torch.equal(aux["unmet_t"]==0,aux["ok"])
    aux["mass"]=d["mass"]
    more=intervention(net,g,r)
    torch.testing.assert_close(more["dist"],more["up"]+more["down"],atol=1.e-12,rtol=0)
    keep={k:v for k,v in aux.items() if k in ("moves","net","gap_t","power_t","unmet_t",
         "targets","ok","margin","theta","B","err_abs","initial","x0","initial_s","initial_f","mass")}
    keep.update({k:v for k,v in more.items() if k!="base_y"})
    keep.update(loss=r["loss"],x15=d["x"][-1])
    # Record the first re-exit of each trajectory on the same raw-target scale as X11.
    start=aux["ok"][:-1]&~aux["ok"][1:]
    j=torch.arange(g.batch_size)
    t=start.long().argmax(0)
    failure=(d["cap_deficit"][t+1,j]>1.e-6)&d["tgt"]
    which=(d["cap_deficit"][t+1,j]/d["qmin"].clamp_min(.1)).masked_fill(~failure,-torch.inf).argmax(1)
    rise=(d["x"][t+1,j,which]-d["x"][t,j,which]>1.e-12)&(d["G"][t+1,j,which]>d["G"][t,j,which])
    top=torch.maximum(d["source"][t,j,which],d["full"][t,j,which])
    keep.update(exit=torch.where(start.any(0),t,-1),added=rise&start.any(0),
                top=(top-d["x"][t+1,j,which]<=1.e-12)&start.any(0))
    return d,keep,residual


@torch.no_grad()
def worker(item):
    torch.set_num_threads(1)
    arm,s=item
    key=arm+str(s)
    receipt=lock()
    dst=DEST/(key+".json")
    if dst.exists():
        assert read(dst)["lock"]==receipt
        return key,sha(dst)
    folder=FULL/key
    folder.mkdir(exist_ok=True)
    m=Dual("base",s).requires_grad_(False) if arm=="base" else load(arm,s)
    fingerprint=state(m.state_dict())
    stats={}
    keep={}
    for tag in TAGS:
        panels,meta=get_graphs(tag)
        for name,(g,base,mask) in panels.items():
            prefix=f"{tag}_{name}"
            writes=[]
            hook=m.base.core.memory.register_forward_hook(lambda *a:writes.append(1))
            begin=perf_counter()
            try:
                r=m(g,mask,True)
            finally:
                hook.remove()
            elapsed=perf_counter()-begin
            assert len(writes)==15
            d,small,error=task_stats(r,m,g,base,mask,"N" if name=="N" else "D")
            if arm=="base" and tag in ("id_24","ood_42"):
                block=("event_"+tag+"_D") if name=="event" else prefix
                historical=OUT/"release"/f"eval_sq{s}.npz"
                assert sha(historical)==read(historical.with_suffix(".json"))["compact"]
                with np.load(historical) as a:
                    for k in ("ok","theta","power_t","margin"):
                        np.testing.assert_allclose(small[k].numpy(),a["err_"+block+"/"+k],rtol=1.e-7,atol=1.e-8)
            fields=write(folder/(prefix+".npz"),d)
            stats[prefix]=dict(n=g.batch_size,raw=fields,seconds=elapsed,peak=error,calls=r["ledger"],
                 corrections=r["fixes"],writes=len(writes),history=meta["keys"],events=meta["events"] if name=="event" else [])
            keep.update({prefix+"/"+k:v for k,v in small.items()})
            del r,d,small
        print("verified",key,tag,flush=True)
    assert state(m.state_dict())==fingerprint
    save(dst,dict(lock=receipt,fields=stats,compact=write(dst.with_suffix(".npz"),keep),state=fingerprint))
    return key,sha(dst)


if __name__=="__main__":
    torch.set_num_threads(1)
    snapshot=lock()
    FULL.mkdir(exist_ok=True)
    DEST.mkdir(exist_ok=True)
    assert not (DEST/"complete.json").exists()
    with ProcessPoolExecutor(6) as pool:
        jobs=dict(pool.map(worker,[(a,s) for a in GROUPS for s in (0,1)]))
    assert snapshot==lock() and len(jobs)==12
    for key,digest in jobs.items():
        f=DEST/(key+".json")
        assert digest==sha(f) and sha(f.with_suffix(".npz"))==read(f)["compact"]
        for prefix,info in read(f)["fields"].items():
            assert sha(FULL/key/(prefix+".npz"))==info["raw"]
    save(DEST/"complete.json",dict(lock=snapshot,jobs=jobs))
    print("EVALUATED",sha(DEST/"complete.json"),flush=True)

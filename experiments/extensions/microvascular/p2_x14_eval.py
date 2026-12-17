"""Strict post-seal evaluation. Each run is independent of the reference trajectories."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from p2_x14_model import (ROOT, SEAL, prev, np, torch, read, sha, save, write, parent,
    ops, state, stack, Policy, Path)
from p2_x14_fit import TRAIN, load, stamp
import p2_x11_scale as ref

OUT=ROOT/"release"
FULL=ROOT/"fields"
MASKS={"boundary":[0],"move":[1,2],"margin":[3,4,7],"risk":[5,6,8],
       "trend":[9],"feedback":[10],"local":[11],"all":list(range(12))}


def contract():
    doc=read(TRAIN/"sealed.json")
    assert doc["lock"]==stamp() and len(doc["jobs"])==4
    for name,digest in doc["jobs"].items():
        assert sha(TRAIN/name/"done.json")==digest
    return dict(seal=sha(TRAIN/"sealed.json"),code=sha(Path(__file__)),
                reference=sha(Path(ref.__file__)),panels=SEAL["lock"]["panels"])


def audit(r,g,base,occ,side,policy):
    d,residual=ref.validate(r,g,base,occ,side)
    x,cap=d["x"],d["tgt"]
    flow=ops.Flow(g)
    gap=d["cap_deficit"]
    margin=((d["Q"].abs()-flow.min+1.e-6)/flow.scale).masked_fill(~cap,torch.inf).amin(2)
    assert torch.equal(margin>=0,d["ok"])
    keep=dict(x0=x[0],initial=x[1]-x[0],x15=x[-1],ok=d["ok"],margin=margin,power_t=d["power"],
              unmet_t=(gap>1.e-6).sum(2),gap_t=gap.amax(2),targets=cap.sum(1),
              net=ops.tv(x[-1],x[0]),moves=ops.tv(x[1:],x[:-1]))
    if "actions" in r:
        keep["theta"]=d["theta"]
    if policy is not None:
        d.update(ops.compress(r["actions"]))
        proposal=d["proposal"]
        torch.testing.assert_close(ops.tv(proposal,d["source"]),d["theta"]*d["B"],rtol=0,atol=3.e-12)
        torch.testing.assert_close(x[1:],x[:-1]+d["alpha"][...,None]*(proposal-x[:-1]),rtol=0,atol=2.e-12)
        torch.testing.assert_close(keep["moves"],d["alpha"]*d["planned"],rtol=0,atol=2.e-12)
        torch.testing.assert_close(d["features"][1:,:,:,1],d["features"][:,:,:,0].diff(dim=0))
        co=g.coordinates()
        max_wrong=0.
        for j in range(14):
            q=d["Q"][j]
            old=ops.nominal(g,co,x[j]).masked_fill(~flow.edge,1.)
            pulse=(ops.nominal(g,co,x[j+1])-ops.nominal(g,co,x[j]))*q/old
            after=q+flow.response(d["G"][j],pulse)
            err=((d["Q"][j+1].abs()-after.abs())/flow.scale).masked_fill(~cap,0.)
            torch.testing.assert_close(err,d["error"][j+1],atol=1.e-8,rtol=1.e-8)
            max_wrong=max(max_wrong,float((err-d["error"][j+1]).abs().max()))
        keep.update({k:d[k] for k in ("alpha","planned","peak","pred","inputs","B","mass")})
        keep["loss"]=r["loss"]
        keep["audit"]=torch.full_like(d["alpha"][0],max_wrong)
        inp=d["inputs"] if policy.arm=="state" else torch.zeros_like(d["inputs"])
        def output(z):
            return policy.head(z).squeeze(-1).sigmoid()
        torch.testing.assert_close(output(inp),d["alpha"],rtol=0,atol=1.e-12)
        for key,cols in MASKS.items():
            z=inp.clone()
            z[...,cols]=0.
            keep["no_"+key]=output(z)
        if policy.arm=="constant":
            assert (d["alpha"]-d["alpha"][0,0]).abs().max()<1.e-12
    assert all(torch.isfinite(t).all() for t in (*keep.values(),*d.values()))
    return d,keep,residual


@torch.no_grad()
def worker(job):
    torch.set_num_threads(1)
    arm,s=job
    key=arm+str(s)
    mark=contract()
    dst=OUT/(key+".json")
    if dst.exists():
        assert read(dst)["lock"]==mark
        return key,sha(dst)
    folder=FULL/key
    folder.mkdir(exist_ok=True)
    learned=arm in ("state","constant")
    if learned:
        m=load(arm,s)
        head=None
        src=dict(full=state(m.state_dict()),frozen=state(m.direction.state_dict()))
        memory=m.direction.base.core.memory
    else:
        m,head,src=ref.frozen(arm,s)
        memory=m.core.memory if m else None
    info,packet={},{}
    saved=prev.DEST/f"l_path{max(0,s)}.npz"
    assert sha(saved.with_suffix(".json"))==SEAL["jobs"][saved.stem]
    assert sha(saved)==read(saved.with_suffix(".json"))["compact"]
    with np.load(saved) as baseline:
        for tag in prev.TAGS:
            panels,meta=prev.get_graphs(tag)
            for lab,(g,base,mask) in panels.items():
                prefix=f"{tag}_{lab}"
                writes=[]
                hook=memory.register_forward_hook(lambda *a:writes.append(1)) if memory else None
                start=perf_counter()
                try:
                    if learned:
                        r=m(g,mask,True)
                    elif arm=="half":
                        r=parent.rollout(m,head,"err","sq",g,mask,True)
                    else:
                        r=ref.standard(g,mask,None)
                finally:
                    if hook:
                        hook.remove()
                elapsed=perf_counter()-start
                assert len(writes)==(0 if arm=="unit" else 15)
                d,small,res=audit(r,g,base,mask,"N" if lab=="N" else "D",m if learned else None)
                n=g.batch_size
                assert bool(d["ok"][0].all())==(lab!="event")
                if lab=="event":
                    assert not d["ok"][0].any()
                if arm=="half":
                    assert (small["theta"]==.5).all()
                if learned:
                    np.testing.assert_allclose((d["proposal"][0]-d["x"][0]).numpy(),
                        baseline[prefix+"/initial"],rtol=0,atol=1.e-12)
                np.testing.assert_allclose(small["x0"].numpy(),baseline[prefix+"/x0"],rtol=0,atol=1.e-12)
                np.testing.assert_allclose(small["power_t"][0].numpy(),baseline[prefix+"/power_t"][0],
                                           rtol=1.e-8,atol=1.e-8)
                info[prefix]=dict(n=n,history=meta["keys"],events=meta["events"] if lab=="event" else [],
                    seconds=elapsed,raw=write(folder/(prefix+".npz"),d),writes=len(writes),
                    peak=res,calls=r["info"]["ledger"],corrections=r["info"]["fixes"],
                    grads=n*16 if arm=="unit" else 0)
                packet.update({prefix+"/"+k:v for k,v in small.items()})
                del d,r,small
            print("closed",key,tag,flush=True)
    if learned:
        assert src["full"]==state(m.state_dict())
    elif m:
        assert state(m.state_dict())==src["backbone"] and state(head.state_dict())==src["head"]
    save(dst,dict(lock=mark,fields=info,source=src,compact=write(dst.with_suffix(".npz"),packet)))
    return key,sha(dst)


if __name__=="__main__":
    torch.set_num_threads(1)
    mark=contract()
    OUT.mkdir(exist_ok=True)
    FULL.mkdir(exist_ok=True)
    assert not (OUT/"complete.json").exists()
    items=[(a,s) for a in ("constant","state","half") for s in range(2)]+[("unit",-1)]
    with ProcessPoolExecutor(7) as pool:
        jobs=dict(pool.map(worker,items))
    assert contract()==mark and len(jobs)==7
    for key,value in jobs.items():
        dst=OUT/(key+".json")
        assert sha(dst)==value
        record=read(dst)
        assert sha(dst.with_suffix(".npz"))==record["compact"]
        for prefix,v in record["fields"].items():
            assert sha(FULL/key/(prefix+".npz"))==v["raw"]
    save(OUT/"complete.json",dict(lock=mark,jobs=jobs))
    print("EVALUATED",sha(OUT/"complete.json"))

"""Post-seal X15 rollout on exactly the synthetic X12 panels."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from p2_x15_model import (ROOT, X14, ARMS, prev, np, torch, read, sha, write,
                          ops, state, Path, SCALE, old)
from p2_x12_data import save
from p2_x15_fit import TRAIN, load, stamp
import p2_x11_scale as ref

OUT=ROOT/"release"
FULL=ROOT/"fields"


def contract():
    doc=read(TRAIN/"sealed.json")
    assert doc["lock"]==stamp() and len(doc["jobs"])==6
    for name,digest in doc["jobs"].items():
        assert sha(TRAIN/name/"done.json")==digest
    assert sha(X14/"release/complete.json")=="367017e4a5ff294f10d84f6f52e8d32d51892192d41141f95ade82a4dba84a6a"
    return dict(seal=sha(TRAIN/"sealed.json"),code=sha(Path(__file__)),
                reference=sha(Path(ref.__file__)),panels=old.SEAL["lock"]["panels"])


def audit(r,g,base,occ,side,m):
    d,residual=ref.validate(r,g,base,occ,side)
    d.update(ops.compress(r["actions"]))
    flow=ops.Flow(g)
    x,y,plan=d["x"][:-1],d["x"][1:],d["proposal"]
    alpha=d["alpha"]
    z=m.head(d["inputs"]).squeeze(-1)
    torch.testing.assert_close(d["z"],z,rtol=0,atol=1.e-12)
    assert not d["inputs"][...,1:3].any()
    if m.arm=="fixed":
        assert not d["inputs"].any() and float(z.max()-z.min())<1.e-12
    if m.arm=="ratio10":
        torch.testing.assert_close(alpha,z.sigmoid(),rtol=0,atol=2.e-12)
    else:
        b=SCALE*z.exp()
        torch.testing.assert_close(b,d["radius"],rtol=1.e-10,atol=2.e-12)
        torch.testing.assert_close(d["move"],b*torch.tanh(d["planned"]/b),rtol=0,atol=3.e-12)
    torch.testing.assert_close(ops.tv(plan,d["source"]),d["theta"]*d["B"],rtol=0,atol=3.e-12)
    torch.testing.assert_close(y,x+alpha[...,None]*(plan-x),rtol=0,atol=2.e-12)
    torch.testing.assert_close(ops.tv(y,x),alpha*ops.tv(plan,x),rtol=0,atol=2.e-12)
    assert (alpha>0).all() and (alpha<=1.).all()
    assert not d["error"][0].any() and not d["inputs"][0,:,9:11].any()
    co=g.coordinates()
    errors=[]
    for j in range(14):
        conduct=ops.nominal(g,co,x[j]).masked_fill(~flow.edge,1.)
        delta=(ops.nominal(g,co,y[j])-ops.nominal(g,co,x[j]))*d["Q"][j]/conduct
        p=d["Q"][j]+flow.response(d["G"][j],delta)
        actual=((d["Q"][j+1].abs()-p.abs())/flow.scale).masked_fill(~flow.cap,0.)
        errors.append((actual-d["error"][j+1]).abs().amax(1))
    err=torch.stack(errors).amax(0)
    assert err.max()<1.e-8
    slack=((d["Q"].abs()-flow.min+1.e-6)/flow.scale).masked_fill(~flow.cap,torch.inf)
    agreed=slack.amin(2)
    assert torch.equal(agreed>=0,d["ok"])
    # The final decision has no successor error. Do not fabricate a T15 preview.
    realized=(slack[1:15]-d["error"][1:]).amin(2)
    keep=dict(x0=x[0],initial=y[0]-x[0],x15=y[-1],ok=d["ok"],margin=agreed,power_t=d["power"],
              unmet_t=(d["cap_deficit"]>1.e-6).sum(2),gap_t=d["cap_deficit"].amax(2),
              targets=flow.cap.sum(1),net=ops.tv(y[-1],x[0]),moves=ops.tv(y,x),actual_pred=realized,
              loss=r["loss"],audit=err)
    keep.update({k:d[k] for k in ("alpha","radius","planned","pred","peak","theta","mass","inputs","z")})
    assert all(torch.isfinite(t).all() for t in (*keep.values(),*d.values()))
    return d,keep,residual


@torch.no_grad()
def worker(job):
    torch.set_num_threads(1)
    arm,seed=job
    key=arm+str(seed)
    mark=contract()
    dst=OUT/(key+".json")
    if dst.exists():
        assert read(dst)["lock"]==mark
        return key,sha(dst)
    folder=FULL/key
    folder.mkdir(exist_ok=True)
    policy=load(arm,seed)
    frozen=state(policy.state_dict())
    saved=prev.DEST/f"l_path{seed}.npz"
    assert sha(saved.with_suffix(".json"))==old.SEAL["jobs"][saved.stem]
    assert sha(saved)==read(saved.with_suffix(".json"))["compact"]
    info,packet={},{}
    with np.load(saved) as baseline:
        for tag in prev.TAGS:
            panels,meta=prev.get_graphs(tag)
            for lab,(g,base,mask) in panels.items():
                prefix=f"{tag}_{lab}"
                writes=[]
                hook=policy.direction.base.core.memory.register_forward_hook(lambda *a:writes.append(1))
                start=perf_counter()
                try:
                    r=policy(g,mask,True)
                finally:
                    hook.remove()
                elapsed=perf_counter()-start
                assert len(writes)==15
                d,small,res=audit(r,g,base,mask,"N" if lab=="N" else "D",policy)
                assert not d["ok"][0].any() if lab=="event" else d["ok"][0].all()
                np.testing.assert_allclose((d["proposal"][0]-d["x"][0]).numpy(),
                    baseline[prefix+"/initial"],rtol=0,atol=1.e-12)
                np.testing.assert_allclose(small["x0"].numpy(),baseline[prefix+"/x0"],rtol=0,atol=1.e-12)
                np.testing.assert_allclose(small["power_t"][0].numpy(),baseline[prefix+"/power_t"][0],
                                           rtol=1.e-8,atol=1.e-8)
                info[prefix]=dict(n=g.batch_size,history=meta["keys"],events=meta["events"] if lab=="event" else [],
                    seconds=elapsed,raw=write(folder/(prefix+".npz"),d),writes=len(writes),
                    peak=res,calls=r["info"]["ledger"],corrections=r["info"]["fixes"])
                packet.update({prefix+"/"+k:v for k,v in small.items()})
                del d,r,small
            print(f"closed {key} {tag}",flush=True)
    assert frozen==state(policy.state_dict())
    save(dst,dict(lock=mark,fields=info,full=frozen,head=state(policy.head.state_dict()),
                  frozen=state(policy.direction.state_dict()),compact=write(dst.with_suffix(".npz"),packet)))
    return key,sha(dst)


if __name__=="__main__":
    torch.set_num_threads(1)
    mark=contract()
    OUT.mkdir(exist_ok=True)
    FULL.mkdir(exist_ok=True)
    assert not (OUT/"complete.json").exists()
    with ProcessPoolExecutor(6) as pool:
        jobs=dict(pool.map(worker,[(a,s) for a in ARMS for s in (0,1)]))
    assert contract()==mark and len(jobs)==6
    for key,value in jobs.items():
        dst=OUT/(key+".json")
        assert sha(dst)==value
        record=read(dst)
        assert sha(dst.with_suffix(".npz"))==record["compact"]
        for prefix,v in record["fields"].items():
            assert sha(FULL/key/(prefix+".npz"))==v["raw"]
    save(OUT/"complete.json",dict(lock=mark,jobs=jobs))
    print("EVALUATED",sha(OUT/"complete.json"))

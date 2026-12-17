"""Read-only after both E24 weights are sealed. Check physical and pricing identities."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from p2_x17_model import (ROOT, X15, PARENT, prev, prior, old, ops, torch, np,
                          read, save, write, sha, state, Path)
from p2_x17_fit import TRAIN, stamp, load

OUT=ROOT/"release"
FULL=ROOT/"fields"
TASKS=tuple((seed,block) for block in ("event","small","N","D") for seed in (0,1))


def contract():
    proof=read(TRAIN/"sealed.json")
    assert len(proof["jobs"])==2 and proof["lock"]==stamp()
    for key,digest in proof["jobs"].items():
        assert sha(TRAIN/key/"done.json")==digest
    return dict(code=sha(Path(__file__)),seal=sha(TRAIN/"sealed.json"),parent=PARENT)


def audit(m,r,g,base,occ,side):
    data,residual=prior.ref.validate(r,g,base,occ,side)
    data.update(ops.compress(r["actions"]))
    d=data
    flow=ops.Flow(g)
    co=g.coordinates()
    x,y=d["x"][:-1],d["x"][1:]
    alpha,plan,s,f=d["alpha"],d["proposal"],d["source"],d["full"]
    assert not d["inputs"][...,1:3].any()
    assert not d["error"][0].any() and not d["features"][0,:,:,1].any()
    torch.testing.assert_close(d["weight"].sum(2),torch.ones_like(alpha),rtol=0,atol=1.e-10)
    torch.testing.assert_close(alpha,m.head["step"](d["inputs"]).squeeze(-1).sigmoid(),atol=2.e-12,rtol=0)
    change=10*m.head["coord"](d["features_head"]).squeeze(-1).tanh().masked_fill(~flow.edge,0.)
    torch.testing.assert_close(change,d["change"],atol=1.e-11,rtol=1.e-10)
    torch.testing.assert_close(d["rank"]+change,d["logits"],atol=1.e-11,rtol=1.e-10)
    diff=f-s
    prob=(d["logits"]-d["price"][...,None]*diff.sign()).sigmoid()
    torch.testing.assert_close(s+diff*prob,plan,rtol=0.,atol=2.e-12)
    torch.testing.assert_close(ops.tv(plan,s),d["theta"]*d["B"],atol=3.e-12,rtol=0)
    torch.testing.assert_close(ops.tv(plan,f),(1-d["theta"])*d["B"],atol=3.e-12,rtol=0)
    torch.testing.assert_close(y,x+alpha[...,None]*(plan-x),atol=2.e-12,rtol=0)
    torch.testing.assert_close(ops.tv(y,x),alpha*ops.tv(plan,x),atol=2.e-12,rtol=0)
    assert ((alpha>0)&(alpha<=1.)).all()
    errors=[]
    for j in range(14):
        conduct=ops.nominal(g,co,x[j]).masked_fill(~flow.edge,1.)
        delta=(ops.nominal(g,co,y[j])-ops.nominal(g,co,x[j]))*d["Q"][j]/conduct
        after=d["Q"][j]+flow.response(d["G"][j],delta)
        actual=((d["Q"][j+1].abs()-after.abs())/flow.scale).masked_fill(~flow.cap,0.)
        errors.append((actual-d["error"][j+1]).abs().amax(1))
    err=torch.stack(errors).amax(0)
    assert err.max()<1.e-8
    slack=((d["Q"].abs()-flow.min+1.e-6)/flow.scale).masked_fill(~flow.cap,torch.inf)
    margin=slack.amin(2)
    assert torch.equal(margin>=0,d["ok"])
    qweight=diff.abs()*prob*(1-prob)
    pos=qweight.masked_fill(diff<=0,0.).sum(-1)
    neg=qweight.masked_fill(diff>=0,0.).sum(-1)
    sensitivity=2*pos*neg/((pos+neg)*d["B"]).clamp_min(1.e-100)
    compact=dict(x0=x[0],initial=y[0]-x[0],x15=y[-1],ok=d["ok"],margin=margin,power_t=d["power"],
         unmet_t=(d["cap_deficit"]>1.e-6).sum(2),gap_t=d["cap_deficit"].amax(2),targets=flow.cap.sum(1),
         net=ops.tv(y[-1],x[0]),moves=ops.tv(y,x),actual_pred=(slack[1:15]-d["error"][1:]).amin(2),
         loss=r["loss"],audit=err,sensitivity=sensitivity,initial_s=s[0],initial_f=f[0],
         mean_shift=(d["change"]*diff.abs()).sum(-1)/(2*d["B"]).clamp_min(1.e-18))
    compact.update({k:d[k] for k in ("alpha","theta","price","planned","pred","peak","mass","B")})
    assert all(t.isfinite().all() for t in (*compact.values(),*data.values()))
    return data,compact,residual


@torch.no_grad()
def run(job):
    torch.set_num_threads(1)
    seed,part=job
    key=f"price{seed}_{part}"
    sig=contract()
    file=OUT/(key+".json")
    if file.exists():
        assert read(file)["lock"]==sig and read(file)["hash"]==sha(file.with_suffix(".npz"))
        return key,sha(file)
    m=load(seed)
    before=state(m.state_dict())
    parent=prev.DEST/f"l_path{seed}.npz"
    rec=read(parent.with_suffix(".json"))
    assert sha(parent)==rec["compact"] and sha(parent.with_suffix(".json"))==old.SEAL["jobs"][parent.stem]
    details,packet={},{}
    with np.load(parent) as baseline:
        for tag in (prev.TAGS[:-1] if part=="small" else (300,)):
            graphs,info=prev.get_graphs(tag)
            for side,(g,base,mask) in graphs.items():
                if part!="small" and part!=side:
                    continue
                prefix=f"{tag}_{side}"
                item=rec["fields"][prefix]
                assert item["history"]==info["keys"] and (side!="event" or item["events"]==info["events"])
                writes=[]
                hook=m.base.core.memory.register_forward_hook(lambda *a:writes.append(1))
                start=perf_counter()
                try:
                    r=m(g,mask,True)
                finally:
                    hook.remove()
                duration=perf_counter()-start
                assert len(writes)==15
                d,compact,err=audit(m,r,g,base,mask,"N" if side=="N" else "D")
                for field in ("x0","initial_s","initial_f"):
                    np.testing.assert_allclose(compact[field].numpy(),baseline[prefix+"/"+field],atol=2.e-12,rtol=0)
                np.testing.assert_allclose(compact["power_t"][0].numpy(),baseline[prefix+"/power_t"][0],
                                           rtol=1.e-8,atol=1.e-8)
                raw=write(FULL/(key+"_"+prefix+".npz"),d)
                details[prefix]=dict(n=g.batch_size,history=item["history"],events=item["events"],raw=raw,
                     seconds=duration,peak=err,calls=r["info"]["ledger"],writes=len(writes),fixes=r["info"]["fixes"])
                packet.update({prefix+"/"+k:v for k,v in compact.items()})
                del r,d,compact
                print(f"verified {key} {prefix}",flush=True)
    assert state(m.state_dict())==before
    save(file,dict(lock=sig,fields=details,weight=before,head=state(m.head.state_dict()),
                   frozen=state(m.base.state_dict()),hash=write(file.with_suffix(".npz"),packet)))
    return key,sha(file)


if __name__=="__main__":
    torch.set_num_threads(1)
    sig=contract()
    OUT.mkdir(exist_ok=True)
    FULL.mkdir(exist_ok=True)
    assert not (OUT/"complete.json").exists()
    with ProcessPoolExecutor(len(TASKS)) as pool:
        jobs=dict(pool.map(run,TASKS))
    count=0
    for key,h in jobs.items():
        file=OUT/(key+".json")
        assert sha(file)==h and read(file)["hash"]==sha(file.with_suffix(".npz"))
        for tag,z in read(file)["fields"].items():
            assert sha(FULL/(key+"_"+tag+".npz"))==z["raw"]
            count+=1
    assert count==30 and sig==contract()
    save(OUT/"complete.json",dict(lock=sig,jobs=jobs))
    print("EVALUATED",sha(OUT/"complete.json"))

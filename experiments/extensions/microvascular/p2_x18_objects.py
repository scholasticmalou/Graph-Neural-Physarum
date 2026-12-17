"""Reconcile each original worst target by identity between the two sealed histories."""
from p2_x18_cross import ROOT,OUT,ops,get,torch,sha,save,read,write,stamp,Path,EPS

torch.set_num_threads(1)
records={}
sources={}
with ops.count() as ledger:
    for seed in (0,1):
        snapshots={}
        for host in "RP":
            _,_,g,mask,d,meta=get(seed,host)
            sources[f"{host}{seed}"]=meta["raw"]
            flow=ops.Flow(g)
            m=((d["Q"].abs()-flow.min+EPS)/flow.scale).masked_fill(~flow.cap,torch.inf)
            assert torch.equal(m.amin(2)>=0,d["ok"])
            snapshots[host]=m[10:16]
            if host=="R":
                first=meta
                base_mask=mask
            else:
                assert first["history"]==meta["history"] and first["events"]==meta["events"]
                assert torch.equal(mask,base_mask)
        for a,b in (("P","R"),("R","P")):
            target=snapshots[a][1:].argmin(2,keepdim=True)
            def at(x):
                return x.gather(2,target).squeeze(-1)
            r,s=snapshots[a],snapshots[b]
            records[f"{a}{seed}/target"]=target.squeeze(-1)
            for side,m in (("host",r),("other",s)):
                for t,part in (("pre",m[:-1]),("post",m[1:]),("t10",m[:1].expand_as(m[:-1]))):
                    v=at(part)
                    assert v.isfinite().all()
                    records[f"{a}{seed}/{side}_{t}"]=v
assert not ledger["all_systems"] and not ledger["adjoints"]
digest=write(OUT/"objects.npz",records)
save(OUT/"objects.json",dict(hash=digest,lock=stamp(),code=sha(Path(__file__)),sources=sources))
print("OBJECTS",digest,dict(ledger))

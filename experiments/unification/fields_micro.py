"""Apply each learned change back to the synthetic U2 panels. No real networks."""
from fields_core import *
from fields_eval import seal,load
from common_gate import micro,core,ops
from execute_eval import source
import csv
from time import perf_counter

OUT=HERE/"micro"
U2=Path(os.environ["GENFP_U2"])


@torch.no_grad()
def trajectory(g,mask,net,pure):
    x=core.backbone.start(g)
    co=g.coordinates()
    pm=core.old.passive_mask(g)
    h=None
    rows=[]
    bill=np.zeros(3,dtype=int)
    with ops.count() as counter:
        for t in range(16):
            eq=micro(g,x,co,mask,pm)
            obj=eq.service
            p=(eq.state.q*eq.transport.drop).sum(1)*ops.POWER
            m=obj.margin(eq.state,True).masked_fill(~obj.mask,torch.inf).amin(1)
            rows.append(dict(x=x,p=p,m=m))
            if t<15:
                inp=condition(eq,1.,torch.zeros_like(eq.state.p))
                if pure:
                    assert not (net.drive(inp.transport,x,inp.top.edge_mask)!=0).any()
                x,h,_=net(inp,co,x,h)
                co.require_feasible(x)
            c=eq.response.calls
            bill+=[c["forward"],c["transpose"],c["reference"]]
    assert tuple(bill[:2])==(60*len(x),30*len(x))
    assert counter["equilibria"]==16*len(x)
    return {k:torch.stack([v[k] for v in rows]).numpy() for k in rows[0]},dict(physical=dict(counter),responses=bill.tolist())


def score(rows,group,arm,seed,keys,x,p,ok):
    for i,key in enumerate(keys):
        track=ok[:,i]
        rows.append(dict(group=group,arm=arm,seed=seed,graph=key,i=i,p0=p[0,i],cost=p[-1,i],
          first=int(track[1] and p[1,i]<p[0,i]*(1.-1.e-8)),
          win=int(track[-1] and p[-1,i]<p[0,i]*(1.-1.e-8)),served=int(track[-1]),
          held=int(track.any() and not (track[:-1]&~track[1:]).any()),losses=int((track[:-1]&~track[1:]).sum()),
          moved=.5*np.abs(np.diff(x[:,i],axis=0)).sum()))


def run(task):
    tag,seed,lock=task
    pure=isinstance(tag,tuple)
    label="_".join(str(z) for z in tag) if pure else f"M_{tag}"
    key=f"local{seed}_{label}"
    path=OUT/key
    if path.with_suffix(".json").exists():
        meta=read(path.with_suffix(".json"))
        assert meta["lock"]==lock and meta["data"]==digest(path.with_suffix(".npz"))
        return key,digest(path.with_suffix(".json"))
    base=U2/"eval"/key
    assert read(U2/"eval/complete.json")["jobs"][key]==digest(base.with_suffix(".json"))
    assert read(base.with_suffix(".json"))["raw"]==digest(base.with_suffix(".npz"))
    store,ledger={},{}
    rows=[]
    with np.load(base.with_suffix(".npz")) as old:
        for block,g,mask,keys,setup in source(tag):
            ref,ok,p=[old[block+"/"+name] for name in ("x","ok","power")]
            score(rows,block,"U2",seed,keys,ref,p,ok)
            ledger[block]=dict(setup=setup)
            for arm in COORDINATES:
                net=load(arm,seed)
                start=perf_counter()
                d,info=trajectory(g,mask,net,pure)
                info["seconds"]=perf_counter()-start
                info["deviation"]=float(abs(d["x"]-ref).max())
                np.testing.assert_allclose(d["x"][0],ref[0],atol=1.e-12,rtol=0.)
                np.testing.assert_allclose(d["p"][0],p[0],rtol=1.e-9,atol=1.e-9)
                if pure:
                    assert info["deviation"]<1.e-7,info
                    np.testing.assert_array_equal(ok,d["m"]>=0)
                    np.testing.assert_allclose(d["p"],p,rtol=1.e-6,atol=1.e-7)
                ledger[block][arm]=info
                score(rows,block,arm,seed,keys,d["x"],d["p"],d["m"]>=0)
                store.update({block+"/"+arm+"/"+k:v for k,v in d.items()})
    with path.with_suffix(".csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(path.with_suffix(".npz"),**store)
    save(path.with_suffix(".json"),dict(lock=lock,data=digest(path.with_suffix(".npz")),
         table=digest(path.with_suffix(".csv")),ledger=ledger))
    print(key,len(rows),flush=True)
    return key,digest(path.with_suffix(".json"))


if __name__=="__main__":
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    lock=[*seal(),digest(Path(__file__)),digest(U2/"eval/complete.json")]
    assert lock[-1]=="6c3fc42e3096134aef90b5e44189e0269cc2cfdf7de4485a9ac113721e20b8be"
    tags=[(300,a) for a in ("event","D","N")]+["id_24","ood_42",42,150,64]
    tags+=[(i,"small") for i in ("id_24","ood_42",42,150)]
    with ProcessPoolExecutor(6) as pool:
        files=dict(pool.map(run,[(tag,s,lock) for tag in tags for s in (0,1)]))
    assert len(files)==24
    save(OUT/"complete.json",dict(lock=lock,files=files))
    print("PASS",digest(OUT/"complete.json"))

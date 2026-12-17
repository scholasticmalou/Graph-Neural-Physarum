"""U9 intervention transfer, directly matched to U8's signed Early trajectory."""
from concurrent.futures import ProcessPoolExecutor
from delivery_core import *
from common_domains import Thermal, Water, Electrical, thermal_inputs

TARGET=HERE/"transfer"


def seal_transfer():
    assert read(HERE/"gate.json")["pin"]==pin()
    return [digest(HERE/"gate.json"),digest(Path(__file__))]


@torch.no_grad()
def job(arg):
    i,family,params,lock=arg
    key=f"{family}{i:03d}"
    path=TARGET/key
    if exists(path,lock):
        return key,digest(path.with_suffix(".json"))
    ds=dict(elec=Electrical,heat=Thermal,water=Water)[family](*params)
    meta=U8/f"transfer/{key}.json"
    assert digest(meta)==read(U8/"transfer/seal.json")["logs"][key]
    assert digest(meta.with_suffix(".npz"))==read(meta)["data"]
    pack,ledger,rows={},{},[]
    with np.load(meta.with_suffix(".npz")) as old:
        for seed in (0,1):
            net=load("early",seed)
            tic=time.perf_counter()
            ds.count.clear()
            x=ds.x
            h=None
            trace=[]
            count=np.zeros(3,dtype=int)
            for t in range(16):
                eq,j=ds.solve(x,t<15)
                m=eq.service.margin(eq.state,True)
                valid=eq.service.mask
                low=m.masked_fill(~valid,torch.inf).amin(1).masked_fill(~valid.any(1),0.)
                trace.append(dict(j=j,m=low,x=x))
                if t<15:
                    nodal=eq.cost_weights if eq.cost_weights is not None else torch.zeros_like(eq.state.p)
                    inp=condition(eq,float(eq.cost_weights is None),nodal)
                    x,h,_=intervene(net,inp,ds.co,x,h,"common" if t in (1,2) else "base")
                    c=inp.response.calls
                    count+=[c["forward"],c["transpose"],c["reference"]]
            assert ds.count["loaded"]==16*len(x) and tuple(count[:2])==(60*len(x),30*len(x))
            ledger[seed]=dict(physical=dict(ds.count),response=count.tolist(),seconds=time.perf_counter()-tic)
            base,alt={},{}
            for name in trace[0]:
                base[name]=old[f"early{seed}/{name}"]
                alt[name]=torch.stack([r[name] for r in trace]).numpy()
                np.testing.assert_array_equal(base[name][:2],alt[name][:2])
                if ds.label=="head100":
                    np.testing.assert_array_equal(base[name],alt[name])
                pack[f"{seed}/{name}"]=alt[name]
            for pos,graph_id in enumerate(ds.keys):
                row=dict(file=key,domain=family,graph=graph_id,n=ds.n,label=ds.label,seed=seed)
                for name,vals in (("base",base),("alt",alt)):
                    j,m=vals["j"][:,pos],vals["m"][:,pos]
                    good=m>=0
                    growth=j[0]-j[-1] if family=="heat" else 1-j[-1]/j[0]
                    row.update({name+"_cost":j[-1],name+"_held":int(good.any() and not (good[:-1]&~good[1:]).any()),
                                name+"_ok":int(good[-1]),name+"_initial_ok":int(good[0]),
                                name+"_win":int(good[-1] and growth>(1.e-6 if family=="heat" else 1.e-8)),
                                name+"_moved":np.abs(np.diff(vals["x"][:,pos],axis=0)).sum()/2})
                rows.append(row)
    if i%24==0 or family=="water":
        print(key,len(rows),flush=True)
    return summary_file(path,rows,pack,lock,ledger)


if __name__=="__main__":
    torch.set_num_threads(1)
    TARGET.mkdir(exist_ok=True)
    lock=seal_transfer()
    matrix=[("elec",(n,g,m)) for n in (24,64) for g in (.5,1.5) for m in ("D","N","M")]
    matrix+=[("water",(n,h)) for n in (22,42) for h in (100,85)]
    matrix+=[("heat",parts) for parts in thermal_inputs()]
    tasks=[(i,family,p,lock) for i,(family,p) in enumerate(matrix) if family!="elec" or p[-1]=="M"]
    with ProcessPoolExecutor(8) as pool:
        files=dict(pool.map(job,tasks))
    assert seal_transfer()==lock and len(files)==200
    save(TARGET/"seal.json",dict(lock=lock,files=files))
    print("PASS",digest(TARGET/"seal.json"))

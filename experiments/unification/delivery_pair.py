"""U9: original step versus a one-shot intervention and its downstream delivery."""
from concurrent.futures import ProcessPoolExecutor
from delivery_core import *


def seal():
    assert read(HERE/"gate.json")["pin"]==pin()
    assert digest(HERE/"delivery_gate.py")==read(HERE/"gate.json")["code"]
    return [digest(HERE/"gate.json"),digest(Path(__file__))]


@torch.no_grad()
def job(params):
    n,seed,guard,block,lock=params
    dest=OUT/f"n{n}_{seed}_{guard}_{block}"
    if exists(dest,lock):
        return dest.name,digest(dest.with_suffix(".json"))
    tic=time.perf_counter()
    r,base,ids,err=fixture(n,seed,bool(guard),block)
    rows=[]
    pack={"base/"+k:t.numpy() for k,t in base.items()}
    for k in CUTS:
        x,h,pre,ref,forecast=r.saved[k]
        for mode in (*ARMS, *(("common23",) if k==2 else ())):
            trace,head=r.run(k,x,h,mode)
            z=head["y"]
            pair=r.match(x,ref,z)
            assert torch.equal(x,base["x"][k-1])
            assert torch.equal(trace["x"][0],x)
            if mode=="hidden" and k==2:
                assert all(torch.equal(trace[l],base[l][k-1:]) for l in trace)
            if mode=="common23":
                assert np.array_equal(pack["2/common/x"][1],z.numpy())
            pack.update({f"{k}/{mode}/"+s:v.numpy() for s,v in trace.items()})
            pack.update({f"{k}/{mode}/first_"+s:v.numpy() for s,v in head.items()})
            for name in ("power","source","gap"):
                q=base[name]
                a=trace[name]
                assert torch.equal(a[0],q[k-1])
                pair.update({name+"_prev":q[k-1],name+"_base1":q[k],name+"_alt1":a[1],
                             name+"_base15":q[-1],name+"_alt15":a[-1]})
            before=base["gap"][:k-1]
            full=torch.cat([before,trace["gap"]],dim=0)
            for name,g in (("base",base["gap"]),("alt",full)):
                pair.update({"peak_"+name:g.amax(0),"area_"+name:g.sum(0),
                             "held_"+name:(g<=1.e-6).all(0)})
            pair.update(proposed=tv(pre["proposal"],head["proposal"]),raw=tv(ref,z),
                        future=tv(base["x"][-1],trace["x"][-1]),
                        alpha=pre["alpha"],alpha2=head["alpha"],theta=pre["theta"],theta2=head["theta"])
            for i in range(len(x)):
                rows.append(dict(n=n,seed=seed,guard=guard,graph=int(ids[i%8]),task="power" if i<8 else "source",
                                 mode=mode,cut=k,**{name:v[i].item() for name,v in pair.items()}))
    stats=dict(seconds=time.perf_counter()-tic,error=err,bill=dict(r.count),setup=len(r.panel.x))
    assert len(rows)==256
    print(dest.name,round(stats["seconds"],2),err,flush=True)
    return summary_file(dest,rows,pack,lock,stats)


if __name__=="__main__":
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    lock=seal()
    work=[(n,seed,guard,block,lock) for n in (24,48) for guard in (0,1) for seed in (0,1) for block in range(4)]
    with ProcessPoolExecutor(8) as pool:
        files=dict(pool.map(job,work))
    assert seal()==lock and len(files)==32
    save(OUT/"seal.json",dict(lock=lock,files=files))
    print("PASS",digest(OUT/"seal.json"))

"""U9: record what the old execution layer actually received, not a later signal."""
from concurrent.futures import ProcessPoolExecutor
from delivery_core import *


@torch.no_grad()
def check(arg):
    n,seed,block=arg
    net=load("early",seed)
    watched=[]
    def audit(_,args):
        f=args[-1]
        assert torch.all(f.targets.sum(1)==1)
        watched.append((f.preview[f.targets].clone(),f.current[f.targets].clone()))
    handle=net.execution.register_forward_pre_hook(audit)
    ids=np.arange(8)+(817000 if n==24 else 818000)+8*block
    panel=make([graph(int(j),n) for j in ids],[True]*8)
    r=Replay(panel,net)
    trace=r.canonical()
    handle.remove()
    assert len(watched)==15
    dr=OUT/f"n{n}_{seed}_1_{block}"
    assert digest(dr.with_suffix(".json"))==read(OUT/"seal.json")["files"][dr.name]
    assert digest(dr.with_suffix(".npz"))==read(dr.with_suffix(".json"))["raw"]
    with np.load(dr.with_suffix(".npz")) as archive:
        np.testing.assert_array_equal(trace["x"].numpy(),archive["base/x"])
    actual=[a[1]*10-1.e-6 for a in watched]
    eq,_,_=panel.solve(trace["x"][-1],False)
    actual.append(eq.service.margin(eq.state)[eq.service.mask]*10)
    torch.testing.assert_close((-torch.stack(actual)).relu(),trace["gap"],atol=1.e-10,rtol=1.e-10)
    events=[]
    for i,(prior,_) in enumerate(watched):
        forecast=r.saved[i+1][-1].predicted[eq.service.mask]*10
        for j in range(16):
            events.append(dict(n=n,seed=seed,graph=int(ids[j%8]),task="power" if j<8 else "source",
                           step=i+1,current=float(actual[i][j]),prior=float(prior[j]*10-1.e-6),
                           readback=float(forecast[j]),actual=float(actual[i+1][j])))
    return events


if __name__=="__main__":
    torch.set_num_threads(1)
    assert digest(OUT/"seal.json")=="c549e0938922b0caf42b7efebc45c1cc7a977163b0c26d0b689f86eda3568a50"
    assert pin()==read(HERE/"gate.json")["pin"]
    with ProcessPoolExecutor(8) as pool:
        cases=[r for rows in pool.map(check,[(n,s,i) for n in (24,48) for s in (0,1) for i in range(4)]) for r in rows]
    assert len(cases)==3840
    with (HERE/"visible.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=cases[0],lineterminator="\n")
        w.writeheader()
        w.writerows(cases)
    for k in ("prior","readback"):
        active=[r for r in cases if r["current"]>=-1.e-6]
        warn=[r for r in active if r[k]<-1.e-6]
        print(k,len(active),len(warn),sum(r["actual"]<-1.e-6 for r in warn))
    print([r for r in active if r["actual"]<-1.e-6])
    print("PASS",digest(HERE/"visible.csv"))

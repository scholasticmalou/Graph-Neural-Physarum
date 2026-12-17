"""U2 closed-loop evaluation. Compare frozen readouts on identical states, including pure controls."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from execute_micro import (HERE, U1, FIT, ARMS, init, state, ops, torch, core, PH, read, save,
                           sha, rollout, inputs, path_rows, mixed)
from execute_fit import proof
from micro_drive import run
import numpy as np
import csv

OUT=HERE/"eval"


def model(name,seed):
    if name=="parent":
        actor,adapt,_=init("local",seed)
        return actor,adapt,None
    seal=read(FIT/"sealed.json")
    path=FIT/f"{name}{seed}"
    assert seal["files"][path.name]==sha(path/"done.json")
    doc=read(path/"done.json")
    assert doc["model"]==sha(path/"e24.pt") and doc["gate"]==seal["gate"]
    a,b,c=init(name,seed)
    assert [state(m.state_dict()) for m in (a,b)]==doc["parent"]
    c.load_state_dict(torch.load(path/"e24.pt",weights_only=True))
    return a,b,c.eval().requires_grad_(False)


def fresh(tag):
    if tag==64:
        return PH.generate_synthetic_microvascular_dataset(num_graphs=32,n_min=64,n_max=64,seed=16132064)
    return inputs(tag)


def source(tag):
    if type(tag)==tuple:
        n,side=tag
        graphs,meta=core.original.prev.get_graphs(n)
        rows=graphs.items() if side=="small" else [(side,graphs[side])]
        for arm,(g,base,mask) in rows:
            keys=meta["keys"]
            if arm=="event":
                keys=[keys[row["graph_idx"]] for row in meta["events"]]
            yield str(n)+"_"+arm,g,mask,keys,{}
    else:
        d=fresh(tag)
        keys=ops.sample_keys(d)
        for ids in ([(0,3)] if isinstance(tag,str) else [(0,3),(1,2)]):
            g,base,ledger=mixed(d,ids)
            yield f"M_{tag}_{ids[0]}{ids[1]}",g,None,keys,ledger


def verify(r,g,mask,parent):
    flow=ops.Flow(g)
    co=g.coordinates()
    d=ops.compress(r["frames"])
    a=ops.compress(r["actions"])
    x=d["x"]
    for w in x:
        co.require_feasible(w)
    assert ((x[1:]>=torch.minimum(x[:-1],a["proposal"])-1e-12) &
            (x[1:]<=torch.maximum(x[:-1],a["proposal"])+1e-12)).all()
    dp=torch.stack([flow.drop(p) for p in d["P"]])
    torch.testing.assert_close(dp*d["G"],d["Q"],atol=1e-8,rtol=1e-9)
    torch.testing.assert_close((d["Q"]*dp).sum(2)*ops.POWER,d["power"],atol=1e-8,rtol=1e-9)
    inj=torch.stack([flow.net(q) for q in d["Q"]])
    assert (inj-g.node_inflow.masked_fill(~flow.free,0.)).abs().max()<1e-8
    assert (d["P"]-g.bc_pressure).masked_fill(~g.fixed_mask,0.).abs().max()<1e-9
    assert torch.equal(r["ok"],d["cap_deficit"].amax(2)<=1e-6)
    assert torch.isfinite(r["loss"]).all()
    dq=ops.tv(x[1:],x[:-1])
    torch.testing.assert_close(dq,a["move"],atol=1e-10,rtol=1e-10)
    if parent:
        a["forecast"]=a["executed_preview"]
        a["err"]=a["error"]
        a["prior_margin"]=core.predicted_margin(flow,a["forecast"])
        a["margin_hat"]=a["prior_margin"]
    else:
        torch.testing.assert_close(a["credit"].sum(2),a["mean_before"],atol=1e-7,rtol=1e-7)
    err=((d["Q"][1:-1].abs()-a["forecast"][:-1].abs())/flow.scale).masked_fill(~flow.cap,0.)
    torch.testing.assert_close(err,a["err"][1:])
    a["projection"]=dq/a["planned"].clamp_min(1e-14)
    a["changed"]=ops.tv(x[1:],x[:-1]+a["projection"][...,None]*(a["proposal"]-x[:-1]))
    return dict(**d,ok=r["ok"],margin=r["margin"],**{k:a[k] for k in
                ("alpha","theta","planned","move","projection","changed","proposal","forecast",
                 "prior_margin","margin_hat","err")})


@torch.no_grad()
def job(item):
    seed,name,tag=item
    torch.set_num_threads(1)
    label="_".join(map(str,tag)) if isinstance(tag,tuple) else f"M_{tag}"
    key=f"{name}{seed}_{label}"
    log=OUT/f"{key}.json"
    if log.exists():
        record=read(log)
        assert record["code"]==sha(Path(__file__)) and record["csv"]==sha(log.with_suffix(".csv"))
        assert record["raw"]==sha(log.with_suffix(".npz"))
        return key,sha(log)
    actor,adapt,layer=model(name,seed)
    rows,pack,meta=[],{},{}
    for block,g,mask,keys,setup in source(tag):
        tic=perf_counter()
        if layer is None:
            r=run(actor,adapt,g,mask,True)
        else:
            r=rollout(actor,adapt,layer,g,mask,True)
        meta[block]=dict(setup=setup,seconds=perf_counter()-tic,ledger=r["info"])
        d=verify(r,g,mask,layer is None)
        if name!="local":
            assert d["changed"].max()<1e-9
        if layer is None and tag!=64:
            ref = U1/f"eval/micro_{tag}_split{seed}.npz"
            with np.load(ref) as gold:
                np.testing.assert_array_equal(d["x"].numpy(),gold[block+"/x"])
        sample=path_rows(block,name,seed,keys,d["power"],d["ok"],d["move"],d["changed"])
        for i,s in enumerate(sample):
            ok=d["ok"][:,i]
            prior=d["prior_margin"][:,i]
            forecast=d["margin_hat"][:,i]
            risky=(prior<0)&ok[:-1]
            s.update(held=int("1" in s["states"] and "10" not in s["states"]),
                     rescue=int(ok[1]),cross=int(risky.sum()),
                     cleared=int((risky&(forecast>=0)).sum()),harm=int((ok[:-1]&~ok[1:]).sum()),
                     missed=int((ok[:-1]&~ok[1:]&(forecast>=0)).sum()),
                     stall=int((d["move"][:,i]<1e-6).sum()),
                     rate=d["projection"][:,i].mean().item(),
                     reshaped=int((d["changed"][:,i]>1e-8).sum()),
                     deficit=float(d["cap_deficit"][1:,i].amax(1).sum()))
        rows.extend(sample)
        pack.update({block+"/"+k:v.numpy() for k,v in d.items()})
    with log.with_suffix(".csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(log.with_suffix(".npz"),**pack)
    save(log,dict(code=sha(Path(__file__)),csv=sha(log.with_suffix(".csv")),n=len(rows),
                  raw=sha(log.with_suffix(".npz")),groups=meta))
    print(key,len(rows),sum(s["last"] for s in rows),sum(s["held"] for s in rows),flush=True)
    return key,sha(log)


if __name__=="__main__":
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    assert not (OUT/"complete.json").exists()
    sig=proof()
    assert read(FIT/"sealed.json")["gate"]==sig
    mix=["id_24","ood_42",42,150,64]
    existing=set(read(U1/"fit/split0/done.json")["train"])
    for tag in mix:
        current=ops.sample_keys(fresh(tag))
        assert len(set(current))==len(current) and existing.isdisjoint(current)
        existing.update(current)
    pure=[(300,a) for a in ("D","N","event")]+[(t,"small") for t in core.original.prev.TAGS[:-1]]
    planned=[(i,k,t) for t in mix+pure for i in (0,1)
             for k in (("parent",*ARMS) if t in mix else ARMS)]
    with ProcessPoolExecutor(10) as pool:
        jobs=dict(pool.map(job,planned))
    assert len(jobs)==len(planned)==58
    save(OUT/"complete.json",dict(code=sha(Path(__file__)),fit=sha(FIT/"sealed.json"),jobs=jobs))
    print("PASS",len(jobs),sha(OUT/"complete.json"))

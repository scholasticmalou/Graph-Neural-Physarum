"""X4 environment bridge. Detect locked-state drift and require a local paired anchor."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import torch
from p2_factors import (OUT,ARMS,SEEDS,Frozen,old,ops,read,save,sha,head,
                        decision)
from p2_factors_fit import stamp, sweep
from p2_factors_admit import census


@torch.no_grad()
def cycle(seed):
    g,occ,entries=next(census(seed))
    target=next(i for i,e in enumerate(entries) if (e["graph"],e["edge"],e["side"])==(0,7,"N"))
    m=Frozen(seed)
    net=head(seed)
    co,flow,tp=g.coordinates(),ops.Flow(g),ops.topology(g)
    pendant=[4,12,20]
    u,v=g.edge_index[target]
    nodes=set(pendant)
    touched=[i for i in g.edge_mask[target].nonzero().flatten().tolist()
             if int(u[i]) in nodes or int(v[i]) in nodes]
    assert {int(t[i]) for i in touched for t in (u,v)}==nodes|{2}
    assert not g.node_inflow[target,pendant].any() and not g.fixed_mask[target,pendant].any()
    assert not g.capillary_mask[target,touched].any()
    h,previous,x=None,None,old.start(g)
    records=[]
    with ops.count() as bill:
        for t in range(15):
            now=ops.solved(g,co,occ,x)
            outputs=[]
            def sink(module,inputs,result):
                outputs.append(result)
            hook=m.core.service_paths.register_forward_hook(sink)
            try:
                y=[]
                for direction in (0,-1,1):
                    p=now["P"].clone()
                    value=p[target,2].clone()
                    endpoint=value if not direction else torch.nextafter(value,value+direction)
                    p[target,pendant]=endpoint
                    dp=flow.drop(p)
                    q=dp*now["G"]
                    z=dict(now,P=p,dP=dp,Q=q)
                    a,b,_=ops.propose(m,g,tp,co,x,z,h)
                    y.append((a+b)*.5)
                    if direction:
                        fixed=m.core.service_paths.register_forward_hook(lambda *args:outputs[0])
                        try:
                            aa,bb,_=ops.propose(m,g,tp,co,x,z,h)
                        finally:
                            fixed.remove()
                        matched=(aa+bb)*.5
                        change=(q[target]-now["Q"][target]).abs().max()
                        records.append(dict(t=t,sign=direction,
                            field=change.item(),signal=(outputs[-1][1][target]-outputs[0][1][target]).abs().max().item(),
                            move=ops.tv(y[-1],y[0])[target].item(),
                            with_paths_fixed=ops.tv(matched,y[0])[target].item()))
            finally:
                hook.remove()
            s,f,h=ops.propose(m,g,tp,co,x,now,h)
            x,row=decision(net,"h",flow,g,co,x,now,s,f,previous,False)
            previous=row["features"][...,0]
        final=ops.solved(g,co,occ,x)
    assert max(r["field"] for r in records)<1.e-8
    return dict(numerics=records,cost=bill,edges=touched,seed=seed,terminal=bool(final["cap_feasible"][target]))


def supplement():
    files=read(OUT/"audit_files.json")
    delta={}
    for f,h in files.items():
        assert sha(OUT/f)==h
        r=read(OUT/f)
        assert r["lock"]==stamp()
        delta[f]=r["changed"]
    assert any(delta.values())
    probes=[cycle(s) for s in SEEDS]
    print("MAX",[(max(v["move"] for v in p["numerics"]),max(v["with_paths_fixed"] for v in p["numerics"])) for p in probes])
    save(OUT/"environment_probe.json",dict(changed=delta,audits=files,probes=probes,code=sha(Path(__file__))))


def anchor():
    probe=read(OUT/"environment_probe.json")
    assert probe["code"]==sha(Path(__file__)) and probe["audits"]==read(OUT/"audit_files.json")
    assert all(sha(OUT/f)==v for f,v in probe["audits"].items())
    assert any(p for rr in probe["changed"].values() for p in rr if p["prior"]!=p["local"] or p["err"]>1.e-3)
    current=read(OUT/"prefix.json")
    assert current["stamp"]==stamp()
    # Retain the original prefix verdict. The expanded verdict additionally tests all
    # training events at E0; any endpoint disagreement forces the matched control.
    snapshot=OUT/"prefix_short.json"
    if not snapshot.exists():
        save(snapshot,current)
    origin=read(snapshot)
    assert current["results"]==origin["results"]
    save(OUT/"prefix.json",dict(**{**origin,"replicate":True},
         initial_check=sha(snapshot),full_check=sha(OUT/"environment_probe.json"),
         reason="E0 training set shows cross-machine divergence after matched starts"))
    with ProcessPoolExecutor(max_workers=4) as pool:
        completed=sweep(pool,"o")
    save(OUT/"matched.json",dict(stamp=stamp(),runs=completed))
    save(OUT/"environment.json",dict(audits=probe["audits"],probe=sha(OUT/"environment_probe.json"),
         prefix=sha(OUT/"prefix.json"),baseline=sha(OUT/"matched.json")))
    print("MATCHED",sha(OUT/"matched.json"),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1]=="probe":
        supplement()
    elif sys.argv[1]=="anchor":
        anchor()
    else:
        raise ValueError(sys.argv)

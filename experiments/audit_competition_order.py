"""A single shared monotone response, chosen on validation boundaries only."""
from pathlib import Path
import json
import sys

import torch

import audit_competition_frontier as f


a,e=f.a,f.e
# Counts refer to distinct bid levels, not edge IDs. Missing capacity is a failure.
WIDTHS=(1,2,3,4,6,8,12,16,24,32)
GRID=[(k,l) for k in WIDTHS for l in WIDTHS]


@torch.no_grad()
def probe(g,x,logits):
    c=a.ADAPTER.coordinates(g)
    margin,cost=f.physics(g,c,x)
    assert -e.TOL<=float(margin)<=-e.TOL+2e-6
    levels=logits[c.edge_mask].unique().sort(descending=True).values
    candidates={}
    for k,l in GRID:
        if k+l>len(levels):
            continue
        buyer=(logits>=levels[k-1])&(x<c.upper)
        seller=(logits<=levels[-l])&(x>c.lower)
        u,v=x*buyer,x*seller
        if not u.sum() or not v.sum():
            continue
        z=x+f.TV*(u/u.sum()-v/v.sum())
        if (z<c.lower).any() or (z>c.upper).any():
            continue
        candidates[f"{k}:{l}"]=z
    if not candidates:
        return {}
    trial=torch.cat(list(candidates.values()))
    assert (a.tv(x,trial)-f.TV).abs().max()<1e-10
    m,costs=f.batch_physics(g,trial)
    relative=1-costs/cost
    return {key:float(relative[j]) for j,key in enumerate(candidates)
            if m[j]>=-e.TOL and relative[j]>f.EPS}


@torch.no_grad()
def run(shard):
    torch.set_num_threads(1)
    a.enable_strict_determinism(0)
    val=shard<0
    if val:
        head,j=divmod(-shard-1,2)
        split="val"
        j*=8
        known=[]
    else:
        split,head,j=e.JOBS[shard]
        known=e.read(Path(f"ordered/{shard}.json"))
        assert Path("order_validation.json").exists()
    old,g,x0,x,_=e.inputs(split,head,j,not val)["wide"]
    c=a.ADAPTER.coordinates(g)
    top=a.prepare_topology(g)
    models=e.lock()
    data=[]
    for seed in (0,1):
        model=models[f"path{seed}"]
        bound=model.bind_graph(g,top)
        h=a.prefix(model,old,x0,x,c,top)
        state=x
        done=set()
        for t in range(1,16):
            action,h=bound(a.fields(g,c,top,state),top,h,c,state,x)
            y=a.propose(state,action,c)
            before,_=f.physics(g,c,state)
            after,_=f.physics(g,c,y)
            for n in ((before>=-e.TOL)&(after< -e.TOL)).nonzero().flatten().tolist():
                if n in done:
                    continue
                done.add(n)
                sl=slice(n,n+1)
                one=g.slice(sl)
                if val:
                    row=f.investigate(one,x[sl],h[sl],state[sl],y[sl],model)
                else:
                    row,=[r for r in known if r["i"]==j+n and r["seed"]==seed and r["crossing"]==t]
                z=state[sl]+row["fraction"]*(y[sl]-state[sl])
                chart=a.ADAPTER.coordinates(one)
                topo=a.prepare_topology(one)
                score,_=model.bind_graph(one,topo)(a.fields(one,chart,topo,z),topo,h[sl],chart,z,x[sl])
                results=probe(one,z,score)
                tangent=row["witness"]["tangent"] if row["witness"] else None
                data.append(dict(split=split,head=head,i=j+n,seed=seed,crossing=t,
                                 relost=row.get("relost"),solutions=results,
                                 outward=tangent is not None and tangent["slope"]<0))
            state=y
    if not val:
        assert len(data)==len(known)
    Path(f"grid/{shard}.json").write_text(json.dumps(data,allow_nan=False))
    print("verified",shard,len(data))


def evaluate(rows):
    choices={}
    for k,l in GRID:
        key=f"{k}:{l}"
        vals=[r["solutions"][key] for r in rows if key in r["solutions"]]
        choices[key]=(len(vals),sum(vals))
    best=max(choices,key=choices.get)
    return dict(n=len(rows),best=best,best_count=choices[best][0],any_count=sum(bool(r["solutions"]) for r in rows))


def finish(val):
    if val:
        rows=sum([e.read(Path(f"grid/{i}.json")) for i in range(-4,0)],[])
        result=evaluate(rows)
        Path("order_validation.json").write_text(json.dumps(result))
        print(result)
    else:
        rows=sum([e.read(Path(f"grid/{i}.json")) for i in range(10)],[])
        assert len(rows)==53
        valid=e.read(Path("order_validation.json"))
        result={"val":valid}
        for k,group in (("test",rows),("relost",[r for r in rows if r["relost"]]),
                        ("outward",[r for r in rows if r["relost"] and r["outward"]])):
            result[k]=evaluate(group)
            result[k]["transfer"]=sum(valid["best"] in r["solutions"] for r in group)
        print(result)
        Path("GENFP_COMPETITION_ORDER_2026-12-12.json").write_text(json.dumps(
            dict(results=result,rows=rows),allow_nan=False,indent=2))


if __name__=="__main__":
    key=sys.argv[1]
    if key in ("val","summary"):
        finish(key=="val")
    else:
        run(int(key))

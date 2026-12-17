"""After the first verified recovery, change the requirement, not the actor or its memory."""
from pathlib import Path
from dataclasses import replace
from statistics import fmean
import math
import json
import sys

import torch
import evaluate_condition as ev
from summarize_competition import cluster

a, e = ev.a,ev.e


@torch.no_grad()
def branch(model, batch, strict, alternate=None):
    old,g,x0,start,_ = batch
    c = a.ADAPTER.coordinates(g)
    top = a.prepare_topology(g)
    users = g.node_mask & ~g.effective_res_mask()
    delta = (g.effective_h_min()-old.effective_h_min()).masked_fill(~users,0.)
    assert delta.min()>=0
    x=start
    h=a.prefix(model,old,x0,x,c,top)
    if alternate is not None:
        guest_h=a.prefix(alternate,old,x0,x,c,top)
    switched=torch.zeros(len(x),dtype=torch.bool)
    first=torch.zeros(len(x),dtype=torch.long)
    moved=[]
    deficits=[]
    power=[]
    for j in range(15):
        # Only an exogenous scenario change. The policy gets no service flag.
        threshold = torch.where(switched[:,None],old.effective_h_min(),g.effective_h_min())
        live=replace(g,h_min_node=threshold)
        policy=model.bind_graph(live,top)
        obs=a.fields(live,c,top,x)
        action,h=policy(obs,top,h,c,x,start)
        if alternate is not None:
            guest_action,guest_h=alternate.bind_graph(live,top)(obs,top,guest_h,c,x,start)
            action=torch.where(switched[:,None],guest_action,action)
        y=a.propose(x,action,c)
        moved.append(a.tv(x,y))
        x=y
        d,p=e.score(g,c,x)
        depth=d.amax(1)
        p0=e.score(old,c,x)[0].amax(1)
        for n in (~switched).nonzero().flatten().tolist():
            assert abs(float(depth[n])-strict[n]["path"][j+1])<1e-8
            assert abs(float(p[n])-strict[n]["diss_t"][j+1])<1e-8
        deficits.append(torch.where(switched,p0,depth))
        power.append(p)
        reached = ~switched & (depth<=e.TOL)
        first[reached]=j+1
        switched |= reached
    loose,_=e.score(old,c,x)
    result=[]
    for i,r in enumerate(strict):
        k=int(first[i])
        assert k==(r["first_service"] or 0)
        applicable=0<k<15
        if not applicable:
            torch.testing.assert_close(x[i],x.new_tensor(r["final"]))
        ok=bool(loose[i].amax()<=e.TOL)
        result.append(dict(first=k,eligible=applicable,relaxed_ok=ok,strict_ok=r["ok"],
            strict_stable=applicable and max(r["path"][k:])<=e.TOL,
            relaxed_stable=applicable and all(z[i].item()<=e.TOL for z in deficits[k:]),
            strict_diss=r["diss"],relaxed_diss=float(p[i]),
            would_pass_original=bool(depth[i]<=e.TOL),
            post_move=float(sum(z[i] for z in moved[k:])),strict_post=sum(r["moves"][k:]),
            powers=[float(z[i]) for z in power],depths=[float(z[i]) for z in deficits]))
    return result


def run(i,ref):
    split,h,j=e.JOBS[i-60]
    file=Path(f"eval/{'ref' if ref else ''}{i}.json")
    d=e.read(file)
    cases=e.inputs(split,h,j,True,folder=Path("next"))
    models=({"margin"+str(s):ev.c.base("margin",s) for s in (0,1)} if ref else
            {k+str(s):ev.trained(k,s) for k in ev.u.ARMS for s in (0,1)})
    rows={}
    for name,m in models.items():
        assert d["hashes"][name]==a.sha256_tensors(m.state_dict())
        rows[name]={k:branch(m,b,d["outputs"][k][name]) for k,b in cases.items()}
        if ref:
            guest=ev.c.base("w1",int(name[-1]))
            assert a.sha256_tensors(guest.state_dict())==d["hashes"]["w1"+name[-1]]
            rows["handoff"+name[-1]]={k:branch(m,b,d["outputs"][k][name],guest) for k,b in cases.items()}
    payload=dict(rows=rows,source=e.digest(file))
    Path(f"release/{file.name}").write_text(json.dumps(payload,allow_nan=False))
    print(file,flush=True)


def summary(reference,*,arms=None):
    result={}
    if arms is None:
        arms=("margin","handoff") if reference else ("margin","handoff",*ev.u.ARMS)
    for arm in arms:
        for task in ("tight","wide"):
            rows=[]
            for i in range(60,70):
                file=f"{'ref' if arm in ('margin','handoff') else ''}{i}.json"
                data=e.read(Path("release")/file)
                assert data["source"]==e.digest(Path("eval")/file)
                size,head,j=e.JOBS[i-60]
                keys=e.read(Path("next/seal.json"))[size]["keys"]
                for s in (0,1):
                    for n,r in enumerate(data["rows"][arm+str(s)][task]):
                        rows.append((keys[j+n],r))
            assert len(rows)==160
            early=[(k,r) for k,r in rows if r["eligible"]]
            both=[(k,r) for k,r in early if r["strict_stable"] and r["relaxed_stable"]]
            rec=dict(eligible=len(early),loose_failed=sum(not r["relaxed_ok"] for _,r in early),
                     loose_ever_failed=sum(not r["relaxed_stable"] for _,r in early),
                     both_stable=len(both),strict_lost=sum(not r["would_pass_original"] for _,r in early))
            for name,pairs in (("eligible",early),("both",both)):
                rec[name+"_diss_pct"]=cluster([(k,dict(ok=True,x=r["relaxed_diss"]),dict(ok=True,x=r["strict_diss"]))
                                                for k,r in pairs],"x",log=True)
                rec[name+"_moves"]=[fmean(r[key] for k,r in pairs) for key in ("strict_post","post_move")]
            result[arm+"/"+task]=rec
            if arm=="margin":
                if task=="tight":
                    baseline={}
                baseline[task]=rows
            if arm=="handoff":
                for (k,r),(kk,v) in zip(rows,baseline[task],strict=True):
                    assert k==kk and r["first"]==v["first"]
                pairs=[(k,dict(ok=r["relaxed_ok"],diss=r["relaxed_diss"]),
                        dict(ok=v["relaxed_ok"],diss=v["relaxed_diss"]))
                       for (k,r),(_,v) in zip(rows,baseline[task],strict=True) if r["eligible"]]
                rec["vs_released_m"]=cluster(pairs,"diss",log=True)
            print(arm,task,rec)
    if not reference:
        Path("release/summary.json").write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    a.enable_strict_determinism(0)
    if sys.argv[1]=="summary":
        summary("ref" in sys.argv)
    else:
        run(int(sys.argv[2]),sys.argv[1]=="ref")

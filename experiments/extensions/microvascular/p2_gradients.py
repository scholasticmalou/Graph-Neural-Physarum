"""Same-batch checks of frozen MicroO gradients, without any optimizer."""
from pathlib import Path
from time import perf_counter
from multiprocessing import get_context
import torch
from p2_check import (old, ROOT, BASE, meter, model, gates, read, data, save, sha,
                      state, pressure, flow_boundary, TOL, SEAL)

DIR = ROOT/"grad"
EPOCHS = ("init",1,4,12,"sealed")


def cos(a,b):
    prod=float(a.norm()*b.norm())
    return None if prod==0. else float(a@b)/prod


def stats(p,e,o):
    return dict(p=float(p.norm()),e=float(e.norm()),old=float(o.norm()),joint=float((p+e).norm()),
                pe=cos(p,e),po=cos(p,o),eo=cos(e,o),
                hurts_e=bool((p+e)@e<0),hurts_p=bool((p+e)@p<0))


def measure(m,g):
    hist=list(old.rollout(m,g))
    for row in hist:
        g.coordinates().require_feasible(row.x)
    pn=torch.stack([pressure(g,z.sol) for z in hist[1:]])
    en=torch.stack([(z.power/hist[0].power.detach()).log() for z in hist[1:]])
    anchor=torch.stack([(hist[t].obj/hist[0].obj.detach()).log() for t in (5,10,15)])
    served=torch.stack([z.sol["cap_feasible"] for z in hist[1:]])
    assert torch.equal(pn==0,served)
    params=list(m.named_parameters())
    vals=[pn.mean(),en.mean(),anchor.mean()]
    groups={}
    for i,(name,p) in enumerate(params):
        block=name.split(".")[0]
        group=("message" if block in ("node_nom","edge_nom","layers") else
               "service" if block in ("summary","service_paths") else
               "recurrent" if block in ("memory","readout") else
               "inactive" if block in ("node_fault","edge_fault") else "physical")
        groups.setdefault(group,[]).append(i)
    grads=[]
    for i,value in enumerate(vals):
        dq=torch.autograd.grad(value,[p for _,p in params],retain_graph=i<2,allow_unused=True)
        grads.append([torch.zeros_like(p).flatten() if d is None else d.detach().flatten()
                      for (_,p),d in zip(params,dq,strict=True)])
    allg=[torch.cat(t) for t in grads]
    assert all(torch.isfinite(t).all() for t in allg)
    bygroup={k:stats(*(torch.cat([t[j] for j in ids]) for t in grads)) for k,ids in groups.items()}
    assert all(bygroup["inactive"][k]==0 for k in ("p","e","old"))
    return (dict(**stats(*allg),terms=[float(t.detach()) for t in vals],groups=bygroup,
                 active=int((~served).sum()),active_graphs=int((~served).any(0).sum()),
                 active_at_t=int((~served[[4,9,14]]).sum()),last=int(served[-1].sum()),
                 per_t=served.sum(1).tolist()),allg,hist[0].sol)


def job(item):
    s,epoch,k=item
    dest=DIR/f"{s}_{epoch}_{k}.json"
    if dest.exists():
        assert read(dest)["stamp"]==stamp
        return dest.name
    tic=perf_counter()
    ids=order[s][k*8:k*8+8]
    g=train.slice(ids)
    m=model(s,epoch)
    start=state(m.state_dict())
    with meter() as ledger:
        # Use the actual D trajectory's first physical state to build the paired N controls.
        d,gd,init=measure(m,g)
        with torch.no_grad():
            n=flow_boundary(g,init)
        v,gn,_=measure(m,n)
    assert ledger["calls"]==32 and ledger["systems"]==256
    if epoch=="init" and k==0:
        ref=read(BASE/f"o{s}"/"history.json")[0]["updates"][0]
        assert abs(d["terms"][2]-ref["loss"])<1e-10 and abs(d["old"]-ref["grad"])<1e-8
    assert all(p.grad is None for p in m.parameters()) and state(m.state_dict())==start
    same={t:cos(a,b) for t,a,b in zip(("p","e","old","joint"),
          [*gd,gd[0]+gd[1]],[*gn,gn[0]+gn[1]],strict=True)}
    save(dest,dict(stamp=stamp,seed=s,checkpoint=epoch,batch=k,ids=ids,state=start,
         D=d,N=v,dn=same,average=stats(*[(a+b)/2 for a,b in zip(gd,gn,strict=True)]),
         seconds=perf_counter()-tic,solves=ledger))
    return dest.name


if __name__=="__main__":
    torch.set_num_threads(1)
    stamp={**gates(),"grad_script":sha(Path(__file__))}
    train=data()
    order=[read(BASE/f"o{s}"/"history.json")[0]["order"] for s in range(2)]
    assert all(sorted(o)==list(range(64)) for o in order)
    DIR.mkdir(exist_ok=True)
    jobs=[(s,ep,k) for s in (0,1) for ep in EPOCHS for k in range(8)]
    tic=perf_counter()
    with get_context("fork").Pool(8) as pool:
        smoke=pool.map(job,[(s,"init",0) for s in (0,1)])
        print("REFERENCE FIRST LOSS AND NORM PASS",flush=True)
        paths=smoke+list(pool.imap_unordered(job,[i for i in jobs if i[1:]!=("init",0)]))
    assert len(set(paths))==80
    save(ROOT/"grad.json",dict(stamp=stamp,files={p:sha(DIR/p) for p in sorted(paths)},wall=perf_counter()-tic))
    print("GRAD PASS",len(paths),flush=True)

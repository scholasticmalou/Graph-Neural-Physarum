"""On identical forward trajectories measure task gradients; no optimizer or backward accumulation."""
from locked import (P,OLD,DEST,Path,a,u,e,digest,lock,dump,params,make,trial,setup,torch,
                    perf_counter,get_context,service,cost_loss,track_gga_calls)

DIR=DEST/"grads"


def tensor(g):
    return torch.cat([x.detach().flatten() for x in g])


def one(job):
    arm,sd,checkpoint,index=job
    file = DIR/f"{arm}{sd}_{checkpoint}_{index}.json"
    if file.exists():
        assert e.read(file)["stamp"]==stamp
        return file.name
    tic=perf_counter()
    key=arm+str(sd)
    a.enable_strict_determinism(3+100*sd)
    m=make(arm,sd).train()
    frozen=e.read(P/"sealed.json")["runs"][key]
    if checkpoint=="init":
        target=frozen["initial"]
    else:
        folder=dict(old=OLD,p0=P)[checkpoint]
        rec=e.read(folder/"sealed.json")["runs"][key]
        target=rec["state"]
        w=folder/key/"e12.pt"
        assert digest(w)==rec["weights"]
        m.load_state_dict(torch.load(w,weights_only=True))
    assert target==params(m)
    task,ids,nom,h=trial.plan(sd)[index]
    for folder in (OLD,P):
        entry=e.read(folder/key/"history.json")[index]
        assert (entry["ids"],entry["nom"],entry["head"],entry["task"])==(ids.tolist(),nom.tolist(),h,task)

    def ref(name,ix):
        item=torch.load(trial.cache(sd,h,name),weights_only=True)
        assert item["model"]==trial.STAMP["weights"][("margin" if name in ("tight","wide") else "w1")+str(sd)]
        return item["y"][ix]

    body=[p for p in m.body.parameters() if p.requires_grad]
    head=[p for p in m.head.parameters() if p.requires_grad]
    split=sum(p.numel() for p in body)
    def grad(value,keep):
        g=torch.autograd.grad(value,body+head,retain_graph=keep,allow_unused=True)
        ans=tensor([torch.zeros_like(p) if v is None else v for v,p in zip(g,body+head)])
        assert torch.isfinite(ans).all()
        return ans

    with track_gga_calls() as counter:
        batch=u.twins(blocks[h],ids,ids,task)
        H,J,_=u.run_pair(m,batch)
        n=len(ids)
        gap=u.gaps(batch[1].slice(slice(0,n)),H[:n])
        old=u.c.excess(gap,ref(task,ids)).mean()
        new=service(gap).mean()
        loose=cost_loss(J[n:],ref("loose",ids)).mean()
        g0,g1,gl=grad(old,True),grad(new,True),grad(loose,False)
        cost=u.c.result(m,u.t.nominal(normals[h],nom))
        normal=cost_loss(cost,ref("nominal",nom)).mean()
        gn=grad(normal,False)
    assert (counter.nominal_calls,counter.other_calls,counter.n1_calls)==(37,35*h,0)
    assert params(m)==target and all(p.grad is None for p in m.parameters())
    norms = {}
    grads = dict(relative=g0,absolute=g1,loose=gl,normal=gn,eff=gl+gn)
    for name,v in grads.items():
        norms[name]=float(v[:split].norm())
    comparisons={}
    for left in ("relative","absolute"):
        v=grads[left]
        combined=(v+gl+gn)/3
        record=dict(total=float(combined.norm()),body=float(combined[:split].norm()))
        for k in ("loose","normal","eff"):
            prod=norms[left]*norms[k]
            record[k]=float(torch.dot(v[:split],grads[k][:split]))/prod if prod else None
        comparisons[left]=record
    if index==0 and checkpoint=="init":
        for name,folder,pressure in (("relative",OLD,old),("absolute",P,new)):
            ref0=e.read(folder/key/"history.json")[0]
            assert max(abs(x-y) for x,y in zip(ref0["loss"],[float(v.detach()) for v in (pressure,loose,normal)]))<1.e-10
            assert abs(comparisons[name]["total"]-ref0["norm"])<1.e-8
    result=dict(stamp=stamp,arm=arm,seed=sd,checkpoint=checkpoint,index=index,task=task,head=h,
                ids=ids.tolist(),nom=nom.tolist(),state=target,body_size=split,meters=counter.to_dict(),
                losses=[float(v.detach()) for v in (old,new,loose,normal)],norms=norms,
                comparisons=comparisons,seconds=perf_counter()-tic)
    dump(file,result)
    return file.name


def run(workers):
    global blocks,normals,stamp
    setup()
    stamp=lock(__file__)
    DIR.mkdir(exist_ok=True)
    blocks=a.blocks("train")
    normals=u.c.normal("train")
    indices=list(range(16))+list(range(32,48))
    for sd in (0,1):
        plan=trial.plan(sd)
        for h in (0,1):
            for task in ("tight","wide"):
                for field in (1,2):
                    ids=[v for i in indices if plan[i][3]==h and plan[i][0]==task
                         for v in plan[i][field].tolist()]
                    assert sorted(ids)==list(range(64))
    jobs=[(arm,sd,ck,i) for ck in ("init","old","p0") for arm in ("sec","plain")
          for sd in (0,1) for i in indices]
    tic=perf_counter()
    with get_context("fork").Pool(workers) as pool:
        first=[j for j in jobs if j[2]=="init" and j[3]==0]
        files=pool.map(one,first)
        print("GATE",files,flush=True)
        for name in pool.imap_unordered(one,[v for v in jobs if v not in first]):
            files.append(name)
            if len(files)%32==0:
                print("GRAD",len(files),flush=True)
    assert len(set(files))==384
    dump(DEST/"gradients.json",dict(stamp=stamp,files={f:digest(DIR/f) for f in sorted(files)},
                 seconds=perf_counter()-tic,workers=workers))
    print("FROZEN",len(files))


if __name__=="__main__":
    import sys
    run(int(sys.argv[1]))

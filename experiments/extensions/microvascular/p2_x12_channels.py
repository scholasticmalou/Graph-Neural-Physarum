"""Post-hoc N300 fixed-state direct readout ablation. No new state transitions or solves."""
from concurrent.futures import ProcessPoolExecutor
from p2_x12_eval import (FULL, DEST, ROOT, lock, get_graphs, load, read, sha, torch, np,
                         ops, passive_mask, Path, save, write)
from p2_x12_model import logits, settle, stimuli, sat


@torch.no_grad()
def audit(key):
    torch.set_num_threads(1)
    arm,seed=key[:-1],int(key[-1])
    loaded=load(arm,seed)
    m=read(DEST/(key+".json"))
    assert m["lock"]==lock()
    panels,_=get_graphs(300)
    info={}
    for label,(g,base,occ) in panels.items():
        tag="300_"+label
        file=FULL/key/(tag+".npz")
        assert sha(file)==m["fields"][tag]["raw"]
        with np.load(file) as z:
            raw={k:torch.from_numpy(z[k]) for k in ("x","P","Q","hidden","source","full","features",
                   "error","weight","message","theta","credit","change","original","dist")}
        flow=ops.Flow(g)
        passive=passive_mask(g)
        groups=[]
        for t in range(15):
            get=lambda name:raw[name][t]
            x=get("x")
            y=raw["x"][t+1]
            a=get("source")
            b=get("full")
            q=get("Q").masked_fill(passive,0.).abs()
            p=flow.drop(get("P")).abs()
            s=stimuli(get("features"),get("error"),flow.cap)
            u=logits(a,b,get("credit"))
            z=x.clamp_min(1.e-14)
            norm=lambda v:v/v.amax(1,keepdim=True).clamp_min(1.e-14)
            aux=torch.stack((sat((b-a)/z),sat((a-x)/z),sat((b-x)/z),norm(q),norm(p),sat(u,10.)),-1)
            def position(local,message):
                c=loaded.coord(torch.cat((get("hidden"),local,message,aux),dim=-1))
                change=10*c.squeeze(-1).tanh().masked_fill(~flow.edge,0.)
                return settle(a,b,u+change,get("theta"))
            real=position(s,get("message"))
            torch.testing.assert_close(real,y,rtol=0.,atol=2.e-12)
            no_message=position(s,get("message")*0.)
            no_function=position(s*0.,get("message")*0.)
            start=get("original")
            dist=ops.tv(real,start)
            torch.testing.assert_close(dist,get("dist"),rtol=0.,atol=3.e-12)
            active=((get("features")[...,0]<.02)&flow.cap).any(1)
            groups.append(dict(dist=dist,message=ops.tv(real,no_message),
                        explicit=ops.tv(real,no_function),residual=ops.tv(no_function,start),
                        active=active,replay=ops.tv(real,y)))
        info.update({label+"/"+k:v for k,v in ops.compress(groups).items()})
        del raw
    return key,write(ROOT/"channel"/(key+".npz"),info)


if __name__=="__main__":
    torch.set_num_threads(1)
    assert read(DEST/"complete.json")["lock"]==lock()
    (ROOT/"channel").mkdir(exist_ok=True)
    keys=[a+str(s) for a in ("f_near","f_path","l_near","l_path") for s in (0,1)]
    with ProcessPoolExecutor(4) as pool:
        jobs=dict(pool.map(audit,keys))
    save(ROOT/"channel/check.json",dict(code=sha(Path(__file__)),release=sha(DEST/"complete.json"),jobs=jobs))
    print("VERIFIED",len(jobs),flush=True)

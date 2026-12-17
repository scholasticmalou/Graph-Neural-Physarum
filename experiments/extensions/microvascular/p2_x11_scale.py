"""X11B. Frozen scale panel. The observed actions are sealed before any alternative scoring."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from unittest.mock import patch
import torch
from p2_x11_panel import (ROOT, OUT, X9, PH, SIZES, panel, event_data, ops, old, rollout, sha, read,
                          new_state, state, write, save, np, Path, stamp)
from p2_trace_blocks import guard
from p2_passive import certified_path_inputs, passive_mask


DIR=ROOT/"scale"
PINS={
 "joint0":"ad46d74509d62f1b6ffa45fd1a39e4e29c78f5a0f43ceb9775a60fa519cd0f99",
 "joint1":"0388741a88786690329ab784fa0db284b322b5f3b5ea8ebf9d8ef851258e131f",
 "damage0":"3c65355f58f3de72ab21c9211124eb1b640ade80c7f1cdbc0890f540456f5720",
 "damage1":"3995f6077b7ad62e8ae6e968d77ddc9fa309313845056d792e44754fc19252a0"}
METHODS=("err","gru","half","joint","damage","unit")
PHASES=("D","N","event")


def signature():
    p=sha(ROOT/"panels.json")
    assert p=="0732b141ca6ad3fb941ca83fbd990a6d10871d42d69168f55a9f632b9b0bf1e6"
    original=read(OUT/"sealed.json")["lock"]["code"]["structure"]
    assert sha(OUT/"structure.json")==original
    assert sha(X9/"p2_coordination.py")==read(OUT/"structure.json")["stamp"]["inputs"]["code"]
    return dict(panels=p,run=sha(Path(__file__)),parent=stamp())


def frozen(name,seed):
    if name=="unit":
        return None,None,dict(engine=sha(Path(PH.__file__)),lr=.25)
    if name in ("joint","damage"):
        tag=name+str(seed)
        folder=ROOT/tag
        rec=read(folder/"done.json")
        assert sha(folder/"e24.pt")==PINS[tag]==rec["weights"]
        m=torch.nn.Module()
        m.core=old.init(seed)
        m.load_state_dict(torch.load(folder/"e24.pt",weights_only=True,map_location="cpu"))
        assert state(m.state_dict())==rec["state"]
        return m.requires_grad_(False).eval(),None,dict(model=rec["state"])
    key="sq"+str(seed)
    m,net=new_state(key)
    tag=("err" if name=="half" else name)+"_"+key
    rec=read(OUT/"sealed.json")["experiments"][tag]
    assert state(m.state_dict())==rec["backbone"] and state(net.state_dict())==rec["initial"]
    if name!="half":
        f=OUT/tag/"e24.pt"
        assert sha(f)==rec["model"]
        net.load_state_dict(torch.load(f,weights_only=True,map_location="cpu"))
        assert state(net.state_dict())==rec["weight"]
    return m,net.requires_grad_(False).eval(),dict(backbone=rec["backbone"],head=state(net.state_dict()))


def standard(g,mask,model):
    chart=g.coordinates()
    frames=[]
    with guard() as fixes,ops.count() as ledger:
        if model is None:
            original=PH.solve_microvascular_flow
            def snapshot(d,graph,**kw):
                sol=original(d,graph,**kw)
                item={k:sol[k].detach() for k in ("P","Q","G","cap_deficit")}
                frames.append(dict(x=chart.to_shares(d.detach()),
                                   power=sol["dissipation"].detach()*ops.POWER,**item))
                return sol
            with patch.object(PH,"solve_microvascular_flow",snapshot):
                result=PH.run_microvascular_mirror_descent(g,steps=15,lr=.25,occluded_edge_mask=mask)
            torch.testing.assert_close(frames[-1]["x"],result["final_shares"],atol=1.e-12,rtol=0)
        else:
            with certified_path_inputs(model,passive_mask(g)):
                for r in old.rollout(model.core,g,mask):
                    frames.append(dict(x=r.x,power=r.power,
                         **{k:r.sol[k] for k in ("P","Q","G","cap_deficit")}))
    ops.check_ledger(ledger,g.batch_size)
    return dict(frames=frames,info=dict(ledger=dict(ledger),fixes=fixes))


def validate(r,g,base,mask,side):
    fields=ops.compress(r["frames"])
    cap=g.edge_mask & g.capillary_mask
    inj=torch.stack([ops.injections(g,frame) for frame in r["frames"]])
    fixed=inj.masked_fill(~g.fixed_mask[None],0.)
    beta=2*torch.minimum(fixed.relu().sum(2),(-fixed).relu().sum(2))/inj.relu().sum(2)-1
    obj=torch.stack([ops.metric(dict(v,dissipation=v["power"]/ops.POWER),g)[1] for v in r["frames"]])
    fields.update(tgt=cap,valid=g.edge_mask,qmin=g.q_min_capillary,obj=obj,beta=beta)
    assert all(v.isfinite().all() for v in fields.values())
    residual=ops.validate({side+"_"+k:v.numpy() for k,v in fields.items()},base,mask,side,
                          dict(calls={"systems":r["info"]["ledger"]["all_systems"]}))
    fields["ok"]=fields["cap_deficit"].amax(2)<=1.e-6
    if "actions" in r:
        assert torch.equal(fields["ok"],r["ok"])
        for k in ("source","full","theta","weight","credit","q_s","q_f","error","B"):
            fields[k]=torch.stack([w[k] for w in r["actions"]])
            assert fields[k].isfinite().all()
        assert len(r["actions"])==15 and not fields["error"][0].any()
    return fields,residual


def target_batch(table,meta,side):
    if side=="event":
        g,occ,_=event_data(table["D"],meta)
        return g,g,occ,"D"
    return table[side],table["D"],None,side


@torch.no_grad()
def work(job):
    torch.set_num_threads(1)
    tag,name,s=job
    key=f"{tag}_{name}_{s}"
    lock=signature()
    model,net,sources=frozen(name,s)
    data,meta=panel(tag)
    report={}
    initial=None
    for lab in PHASES:
        path=DIR/(key+"_"+lab+".npz")
        seal=path.with_suffix(".json")
        if seal.exists():
            prev=read(seal)
            assert prev["lock"]==lock and prev["digest"]==sha(path)
            report[lab]=sha(seal)
            if lab=="D":
                with np.load(path) as z:
                    initial={k:z[k][0] for k in ("Q","P","x")}
            continue
        g,base,mask,side=target_batch(data,meta,lab)
        writes=[]
        hook=model.core.memory.register_forward_hook(lambda *args:writes.append(1)) if model else None
        start=perf_counter()
        try:
            if net is not None:
                r=rollout(model,net,"gru" if name=="gru" else "err","sq",g,mask,True)
            else:
                r=standard(g,mask,model)
        finally:
            if hook:
                hook.remove()
        elapsed=perf_counter()-start
        assert len(writes)==(0 if name=="unit" else 15)
        d,residual=validate(r,g,base,mask,side)
        if name=="half":
            assert (d["theta"]==.5).all()
        if lab=="D":
            initial={k:d[k][0].numpy() for k in ("Q","P","x")}
        if lab=="N":
            for k,v in initial.items():
                np.testing.assert_allclose(v,d[k][0].numpy(),rtol=1.e-8,atol=1.e-8)
        if lab=="event":
            assert not d["ok"][0].any()
        else:
            assert d["ok"][0].all()
        if net is not None:
            assert sources["head"]==state(net.state_dict()) and sources["backbone"]==state(model.state_dict())
        elif model is not None:
            assert sources["model"]==state(model.state_dict())
        digest=write(path,d)
        save(seal,dict(lock=lock,source=sources,key=key,tag=tag,arm=name,seed=s,panel=lab,
                        n=g.batch_size,seconds=elapsed,writes=len(writes),residual=residual,
                        gradients=g.batch_size*16 if name=="unit" else 0,
                        digest=digest,**r["info"]))
        report[lab]=sha(seal)
        del r,d
    print("checked",key,flush=True)
    return key,report


if __name__=="__main__":
    DIR.mkdir(exist_ok=True)
    assert not (DIR/"complete.json").exists()
    jobs=[(n,k,s) for n in SIZES for k in METHODS for s in ((-1,) if k=="unit" else (0,1))]
    with ProcessPoolExecutor(8) as pool:
        finished=dict(pool.map(work,jobs))
    assert len(finished)==33
    for key,tags in finished.items():
        for lab,proof in tags.items():
            f=DIR/(key+"_"+lab+".json")
            assert sha(f)==proof and sha(f.with_suffix(".npz"))==read(f)["digest"]
    save(DIR/"complete.json",dict(lock=signature(),jobs=finished))
    print("SCALE",sha(DIR/"complete.json"),flush=True)

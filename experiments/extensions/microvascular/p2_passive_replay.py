"""X5a: compare the full E0 census and the locked synthetic rollouts. No updates."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from p2_factors import (Frozen, head, ops, state, read, save, sha, X3, reference)
from p2_factors_admit import census, trajectory, summarize
from p2_factors_eval import panels, replay
from p2_passive import certified_path_inputs, passive_mask, routed_state
from p2_passive_gate import OUT, X4, ready


JOBS = [(a, i) for i in (0,1) for a in ("h","sq")]
MODES = ("raw","clean")
STRICT = "34fb798d56032ccb30e038e63b3dc96c4fa393fc4b6a1dcbcc080300ceb8a93b"


def signature():
    return dict(gate=ready(),code=sha(Path(__file__)))


def payload(path, data):
    tmp = path.with_suffix(".pending.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)
    return sha(path)


def flags(g, cert):
    assert not (cert & ~g.edge_mask).any()
    return dict(n=int(g.batch_size), graphs=int(cert.any(1).sum()), edges=int(cert.sum()),
                targets=int((cert & g.capillary_mask).sum()),
                ids=[v.nonzero().flatten().tolist() for v in cert])


def sample(m, arm, seed):
    net = head(seed)
    initial = state(net.state_dict())
    steps = {mode: [] for mode in MODES}
    counts = []
    rounding = []
    sham_count = 0
    for g, occ, keys in census(seed):
        cert = passive_mask(g)
        counts.append(flags(g,cert))
        for mode in MODES:
            hidden = []
            handle = net.merge[-1].register_forward_pre_hook(lambda mod,args:hidden.append(args[0].detach()))
            try:
                with certified_path_inputs(m,cert if mode=="clean" else None):
                    data = trajectory(m,net,arm,True,g,occ,keys)
            finally:
                handle.remove()
            assert len(hidden)==15
            design = torch.stack(hidden,1)
            design = torch.cat([design,torch.ones_like(design[:,:,:1])],dim=-1).numpy()
            for j,v in enumerate(data):
                est = design[j].T @ np.array(v["time"]["action"])/4
                np.testing.assert_allclose(est,v["time"]["param"],rtol=1.e-8,atol=1.e-7)
                steps[mode].append((v, design[j]))
        # masked_fill can change VJP addition order on other rows in the batch.
        # An all-false path mask is the same computational graph with no treatment.
        control = steps["raw"][-len(keys):]
        corrected = steps["clean"][-len(keys):]
        changed = [i for i, ((a,_),(b,_)) in enumerate(zip(control,corrected))
                   if not cert[i].any() and a != b]
        if changed:
            sham_count += 1
            assert cert.any()
            def sham(mod, args):
                return routed_state(args[0],torch.zeros_like(cert)),args[1]
            handle = m.core.service_paths.register_forward_pre_hook(sham)
            try:
                neutral = trajectory(m,net,arm,True,g,occ,keys)
            finally:
                handle.remove()
            for i in range(len(keys)):
                orig,other = control[i][0],corrected[i][0]
                assert all(neutral[i][k]==orig[k] for k in ("ok","rho","e","gain"))
                if not cert[i].any():
                    assert neutral[i]==other,keys[i]
            for i in changed:
                report=dict(**keys[i])
                for k in ("old","time","tol"):
                    for mval in ("action","param"):
                        base=np.asarray(control[i][0][k][mval])
                        after=np.asarray(corrected[i][0][k][mval])
                        report[k+"_"+mval]=float(np.max(abs(after-base)/(1+abs(base))))
                rounding.append(report)
            print("VJP_REDUCTION",arm,seed,len(changed),rounding[-1],flush=True)
    assert all(len(v)==504 for v in steps.values())
    assert state(net.state_dict())==initial and not any(v.grad is not None for v in net.parameters())
    packed = dict(key=np.array([[r["graph"],r["edge"],int(r["side"]=="N")] for r,b in steps["raw"]]),
                  blocked=np.array([len(x) for c in counts for x in c["ids"]]))
    report = {}
    for name, records in steps.items():
        rr = [r for r,b in records]
        packed[name+"_design"] = np.stack([b for r,b in records])
        for k in ("rho","e","ok","gain"):
            packed[name+"_"+k] = np.array([v[k] for v in rr])
        for rule in ("old","time"):
            for k in ("param","action","criterion","rho"):
                packed[name+"_"+rule+"_"+k] = np.array([v[rule][k] for v in rr])
        report[name] = {k:summarize(rr,k) for k in ("old","time")}
    for k,v in packed.items():
        if k.startswith("raw_") and not k.endswith(("_param","_action")):
            live = packed["blocked"]==0
            assert np.array_equal(v[live],packed["clean_"+k[4:]][live]),k
    peak=max((val for x in rounding for k,val in x.items() if k.endswith(("_action","_param"))),default=0.)
    assert peak<=1.e-10,peak
    return packed,dict(counts=counts,summary=report,systems=504*16*2,rounding=rounding,
                       sham_systems=sham_count*28*16)


def net_for(arm,seed,stage):
    name=arm+str(seed)
    model = head(seed)
    if stage=="hist":
        path = X3/name/"e24.pt"
        info = reference(arm,seed)
        digest = info["weights"]
    else:
        label = stage+"_"+name
        info = read(X4/"sealed.json")["runs"][label]
        path = X4/label/"e24.pt"
        digest = info["weight"]
    assert sha(path)==digest
    model.load_state_dict(torch.load(path,weights_only=True))
    assert state(model.state_dict())==info["state"]
    return model.eval().requires_grad_(False), digest


@torch.no_grad()
def held_out(m,arm,seed):
    groups = panels()
    arrays = {}
    report = {}
    systems = 0
    for stage in ("hist","o","p"):
        head0, digest = net_for(arm,seed,stage)
        original = state(head0.state_dict())
        for split,(graphs,occ,keys) in groups.items():
            for side,g in graphs.items():
                tag = "/".join((stage,split,side))
                cert = passive_mask(g)
                stats = dict(mask=flags(g,cert),keys=keys,weight=digest)
                for mode in MODES:
                    prefix=tag+"/"+mode+"/"
                    with certified_path_inputs(m,cert if mode=="clean" else None):
                        data,meta = replay(m,head0,arm,g,occ,stage=="p")
                    systems += meta["systems"]["all_systems"]
                    stats[mode] = meta
                    frames={side+"_"+k:v.numpy() for k,v in data.items()}
                    stats[mode]["mass_check"]=ops.validate(frames,graphs["D"],occ,side,
                                                     dict(calls={"systems":g.batch_size*16}))
                    ok=data["cap_deficit"].amax(-1)<=1.e-6
                    for k,y in dict(x=data["x"],power=data["power"],ok=ok,
                                    gap=data["cap_deficit"].amax(-1),dose=data["theta"],
                                    Q=data["Q"],P=data["P"]).items():
                        vals=y.numpy()
                        if mode=="clean":
                            idx=~cert.any(1).numpy()
                            assert np.array_equal(arrays[tag+"/raw/"+k][:,idx],vals[:,idx]),(tag,k)
                        arrays[prefix+k]=vals
                report[tag]=stats
        assert state(head0.state_dict())==original
    assert systems==3*271*16*2
    return arrays,dict(panels=report,systems=systems)


def do(job):
    arm,seed=job
    torch.set_num_threads(1)
    name=arm+str(seed)
    stamp=signature()
    dst=OUT/("a_"+name+".json")
    if dst.exists():
        j=read(dst)
        assert j["stamp"] in (stamp,dict(stamp,code=STRICT))
        assert all(sha(OUT/k)==s for k,s in j["files"].items())
        return dst.name,sha(dst)
    tic=perf_counter()
    m=Frozen(seed)
    backbone=state(m.state_dict())
    record=dict(stamp=stamp,seed=seed,arm=arm,backbone=backbone,files={})
    for tag,func in (("census",sample),("panels",held_out)):
        data,info = func(m,arm,seed)
        path=OUT/(tag+"_"+name+".npz")
        record["files"][path.name]=payload(path,data)
        assert state(m.state_dict())==backbone
        record[tag]=info
        print(name,tag,info["systems"],round(perf_counter()-tic,2),flush=True)
    record["seconds"]=perf_counter()-tic
    save(dst,record)
    return dst.name,sha(dst)


def passed():
    data=read(OUT/"a_done.json")
    assert data["stamp"]==signature() and len(data["jobs"])==4
    for fn,h in data["jobs"].items():
        assert sha(OUT/fn)==h
        for k,v in read(OUT/fn)["files"].items():
            assert sha(OUT/k)==v
    return sha(OUT/"a_done.json")


if __name__=="__main__":
    sig=signature()
    with ProcessPoolExecutor(max_workers=4) as pool:
        files=dict(pool.map(do,JOBS))
    versions={fn:read(OUT/fn)["stamp"]["code"] for fn in files}
    save(OUT/"a_done.json",dict(jobs=files,stamp=sig,versions=versions))
    print("REPLAY",passed(),flush=True)

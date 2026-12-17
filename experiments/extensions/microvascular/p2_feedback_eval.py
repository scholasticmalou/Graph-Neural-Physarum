"""Frozen synthetic trajectories with explicit equilibrium and response ledgers."""
import argparse
from collections import Counter
import sys
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from unittest.mock import patch

from p2_feedback_transfer import (BASE, X22, ARMS, inherited, rollout, fingerprint,
                                  ops, original, state, old, sha, read, save, np, torch,
                                  predicted_margin, validate_bill, require)
from p2_x20_model import write


def gate_lock():
    path = BASE/"gate.json"
    doc = read(path)
    require(doc["lock"]==fingerprint() and set(doc["checks"])=={"0","1"}, "X24 gate failed")
    return dict(gate=sha(path),source=doc["lock"],eval=sha(BASE/"p2_feedback_eval.py"))


def close(x,y,tol=2e-10):
    torch.testing.assert_close(x,y,atol=tol,rtol=tol)


def audit(net,r,g,base,occ,side,arm):
    d,residual = original.prior.ref.validate(r,g,base,occ,"N" if side=="N" else "D")
    d.update(ops.compress(r["actions"]))
    flow = ops.Flow(g)
    x,y = d["x"][:-1],d["x"][1:]
    q,p,s,f = d["Q"][:-1],d["proposal"],d["source"],d["full"]
    a,th = d["alpha"],d["theta"]
    raw = d["original_alpha"]
    close(d["weight"].sum(-1),torch.ones_like(th))
    assert not d["inputs"][...,1:3].any() and not d["mu"].any()
    assert not d["error"][0].any() and not d["features"][0,:,:,1].any()
    close(raw,net.fixed["step"](d["inputs"]).squeeze(2).sigmoid(),2e-12)
    close(d["eta"],6*net.head(d["context"]).squeeze(-1))
    close(th,d["eta"].sigmoid())
    close(d["raw"],d["rank"]+d["change"])
    close(y,x+a[...,None]*(p-x),2e-12)
    close(ops.tv(y,x),a*ops.tv(p,x),2e-12)
    close(ops.tv(p,s),th*d["B"],3e-12)
    close(ops.tv(p,f),(1-th)*d["B"],3e-12)
    close(d["credit"].sum(-1),
          (d["weight"]*(d["q_f"].abs()-d["q_s"].abs())/flow.scale).sum(-1),1e-8)
    assert (a>=0).all() and (a<=raw).all() and (raw<=1).all()
    if arm!="brake":
        assert torch.equal(raw,a)
    if arm in ("both","execution","local"):
        close(d["executed_preview"],q+a[...,None]*(d["preview"]-q))
    else:
        co = g.coordinates()
        for j in range(15):
            conduct = ops.nominal(g,co,x[j]).masked_fill(~flow.edge,1.)
            pulse = (ops.nominal(g,co,y[j])-ops.nominal(g,co,x[j]))*q[j]/conduct
            close(d["executed_preview"][j],q[j]+flow.response(d["G"][j],pulse))
    err = ((d["Q"][1:].abs()-d["executed_preview"].abs())/flow.scale).masked_fill(~flow.cap,0.)
    close(err[:-1],d["error"][1:])
    margin = predicted_margin(flow,d["Q"])
    pred = predicted_margin(flow,d["executed_preview"])
    assert torch.equal(margin>=0,d["ok"])
    if arm=="brake":
        mechanical = predicted_margin(flow,d["brake_preview"])
        assert torch.equal(a<raw,(margin[:-1]>=0)&(mechanical<0))
    compact = dict(x0=x[0],initial_s=s[0],initial_f=f[0],ok=d["ok"],margin=margin,
                   power_t=d["power"],targets=flow.cap.sum(1),initial=y[0]-x[0],x15=y[-1],
                   gap_t=d["cap_deficit"].amax(-1),unmet_t=(d["cap_deficit"]>1e-6).sum(2),
                   moves=ops.tv(x,y),net=ops.tv(y[-1],x[0]),loss=r["loss"],
                   actual_pred=pred,wrong=(err[:-1]-d["error"][1:]).abs().amax((0,2)),
                   err=err.abs().amax(2))
    if arm=="brake":
        compact["mechanical"]=mechanical
    compact.update({k:d[k] for k in ("eta","alpha","theta","original_alpha","planned",
                                      "pred","mass","B","peak")})
    assert all(t.isfinite().all() for t in (*compact.values(),*d.values()))
    return d,compact,residual


def compare(packet,d,fields,prior,block,arm,unchanged=True):
    # Verify common inputs for every arm; equality of first s/f applies only to a frozen base.
    keys = ["x0"]
    if unchanged:
        keys.extend(("initial_s","initial_f"))
    for k in keys:
        np.testing.assert_allclose(packet[k].numpy(),prior[block+"/"+k],atol=2e-12,rtol=0)
    np.testing.assert_allclose(packet["power_t"][0].numpy(),prior[block+"/power_t"][0],atol=2e-12,rtol=0)
    if arm=="ref" and unchanged:
        for k in ("x15","ok","power_t","margin","alpha","theta","loss","moves"):
            np.testing.assert_array_equal(packet[k].numpy(),prior[block+"/"+k])
        with np.load(fields) as prev:
            for k in ("x","Q","G","P","proposal","raw","error","q_s","q_f","credit","inputs","weight"):
                np.testing.assert_array_equal(d[k].numpy(),prev[k])



def expected_fields(seed,tag,side):
    key = f"joint{seed}_" + (side if tag==300 else "small")
    path = X22/"release"/(key+".json")
    assert sha(path)==read(X22/"release/complete.json")["jobs"][key]
    info = read(path)
    assert sha(path.with_suffix(".npz"))==info["hash"]
    label = f"{tag}_{side}"
    details = info["fields"][label]
    raw = X22/"fields"/(key+"_"+label+".npz")
    assert sha(raw)==details["raw"]
    return path.with_suffix(".npz"),raw,details,info["weight"]


def frozen_load(arm,seed):
    return inherited(seed),arm,True


@torch.no_grad()
def run(job):
    torch.set_num_threads(1)
    home,lock,loader,key,seed,part = job
    name = f"{key}{seed}_{part}"
    out = home/"release"/(name+".json")
    if out.exists():
        entry = read(out)
        assert entry["lock"]==lock and entry["hash"]==sha(out.with_suffix(".npz"))
        return name,sha(out)
    net,arm,unchanged = loader(key,seed)
    assert not any(p.requires_grad for p in net.parameters())
    weight = state(net.state_dict())
    fields,pack = {},{}
    for tag in (original.prev.TAGS[:-1] if part=="small" else (300,)):
        graphs,info = original.prev.get_graphs(tag)
        for side,(g,base,mask) in graphs.items():
            if part!="small" and part!=side:
                continue
            block = f"{tag}_{side}"
            path,raw,prev,initial = expected_fields(seed,tag,side)
            assert info["keys"]==prev["history"] and (side!="event" or info["events"]==prev["events"])
            if loader is frozen_load:
                assert weight==initial
            writes = []
            handle = net.fixed["base"].core.memory.register_forward_hook(lambda *args:writes.append(1))
            try:
                with patch.object(old.parent,"projections",side_effect=AssertionError("old E")), \
                     patch.object(original.Price,"apply",side_effect=AssertionError("price in forward")):
                    tic = perf_counter()
                    result = rollout(net,g,mask,arm,True)
                    duration = perf_counter()-tic
            finally:
                handle.remove()
            assert len(writes)==15
            d,packet,residual = audit(net,result,g,base,mask,side,arm)
            with np.load(path) as prior:
                compare(packet,d,raw,prior,block,arm,unchanged)
            full = home/"fields"/f"{name}_{block}.npz"
            fields[block] = dict(n=g.batch_size,history=prev["history"],events=prev["events"],
                                 raw=write(full,d),seconds=duration,peak=residual,
                                 fixes=result["info"]["fixes"],writes=len(writes),
                                 calls=result["info"]["ledger"],response=result["info"]["response"])
            pack.update({block+"/"+k:v for k,v in packet.items()})
            del d,result,packet
    assert weight==state(net.state_dict())
    save(out,dict(lock=lock,mode=arm,policy=key,weight=weight,seed=seed,fields=fields,
                  hash=write(out.with_suffix(".npz"),pack)))
    print("verified",name,len(fields),"blocks",flush=True)
    return name,sha(out)


def evaluate(home,arms,signature,loader=frozen_load,workers=8):
    torch.set_num_threads(1)
    lock = signature()
    for directory in ("release","fields"):
        (home/directory).mkdir(exist_ok=True,parents=True)
    dest = home/"release/complete.json"
    require(not dest.exists(), "sealed evaluation")
    jobs = [(home,lock,loader,arm,i,part) for i,part in original.TASKS for arm in arms]
    start = perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        finished = dict(pool.map(run,jobs))
    rows = blocks = 0
    for key,h in finished.items():
        path = home/"release"/(key+".json")
        assert sha(path)==h
        report = read(path)
        assert report["lock"]==lock and sha(path.with_suffix(".npz"))==report["hash"]
        for block,entry in report["fields"].items():
            assert sha(home/"fields"/f"{key}_{block}.npz")==entry["raw"]
            n = entry["n"]
            validate_bill(Counter(entry["response"]),report["mode"],n)
            assert entry["calls"]["equilibria"]==entry["calls"]["all_systems"]==16*n
            rows += n
            blocks += 1
    assert rows==894*len(arms) and blocks==30*len(arms)
    assert signature()==lock and len(finished)==len(jobs)
    save(dest,dict(lock=lock,arms=arms,jobs=finished,wall=perf_counter()-start,rows=rows,
                   python=sys.version,numpy=np.__version__,torch=str(torch.__version__)))
    print("PASS",rows,sha(dest))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=8)
    evaluate(BASE,ARMS,gate_lock,workers=parser.parse_args().workers)

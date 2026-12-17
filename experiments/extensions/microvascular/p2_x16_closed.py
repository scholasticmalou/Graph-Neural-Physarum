"""Frozen component interventions: only the internal candidate selection changes."""
import os
import sys
from time import perf_counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

ROOT=Path(__file__).resolve().parent
X15=Path(os.environ["GENFP_X15"])
sys.path.insert(0,str(X15))
import p2_x15_eval as source
from p2_x15_model import (old, prev, ops, state, torch, np, control, read, save, sha, write, backbone)

SPEC=ROOT/"GENFP_MICRO_COMPONENTS_2026-12-15.md"
assert sha(SPEC)=="813ebd6e426be156df863a7d908cb35d4706fc96fb120559a00c928be3140e7a"
PROOF=source.OUT/"complete.json"
assert sha(PROOF)=="a49bec44e26479cd64eccffb203f566e9acc32cf687605a500e52c9cedce8044"
META=read(PROOF)
assert META["lock"]==source.contract()
CLOSED=ROOT/"closed"
RAW=ROOT/"rollouts"
NAMES=("path","soft","s","f","mix","half")
SIDES=("D","N","event")
EPS=1.e-6


def lock():
    return dict(code=sha(Path(__file__)),spec=sha(SPEC),parent=sha(PROOF),torch=str(torch.__version__))


def archived(seed):
    k=f"ratio10{seed}"
    path=source.OUT/(k+".json")
    assert META["jobs"][k]==sha(path)
    receipt=read(path)
    assert receipt["compact"]==sha(path.with_suffix(".npz"))
    net=source.load("ratio10",seed)
    assert state(net.state_dict())==receipt["full"] and not any(p.requires_grad for p in net.parameters())
    return net,receipt,path.with_suffix(".npz")


def candidates(s,f,theta,soft,rank,change):
    return dict(s=s,f=f,mix=s+theta[:,None]*(f-s),soft=soft,
                path=old.settle(s,f,rank+change,theta),
                half=old.settle(s,f,rank+change,torch.full_like(theta,.5)))


def score(net,flow,g,co,sol,x,a,proposal,weights):
    preview=old.parent.realized_preview(flow,g,co,x,proposal,sol)
    slack=(sol["Q"].abs()-flow.min+EPS)/flow.scale
    inputs=control(old.features(g,flow,sol,x,proposal,preview,a,slack)[0],"ratio10")
    w,b,v,c=weights
    h=torch.tanh(torch.bmm(w,inputs.unsqueeze(2)).squeeze(2)+b)
    return ((v[:,0]*h).sum(1)+c[:,0]).sigmoid()


def run(net,g,base,mask,side,arm):
    direction=net.direction
    co=g.coordinates()
    flow,top=ops.Flow(g),ops.topology(g)
    passive=old.passive_mask(g)
    x=backbone.start(g)
    weights=net.views(g.batch_size)
    previous=prior=h=None
    frames,actions,writes=[],[],[]
    callback=direction.base.core.memory.register_forward_hook(lambda *a:writes.append(1))
    with old.certified_path_inputs(direction.base,passive),old.guard() as fixes,ops.count() as ledger:
        for t in range(16):
            sol=ops.solved(g,co,mask,x)
            frames.append(dict(x=x,power=sol["dissipation"]*ops.POWER,
                               **{key:sol[key] for key in ("G","P","Q","cap_deficit")}))
            if t==15:
                break
            s,f,h=ops.propose(direction.base,g,top,co,x,sol,h)
            soft,previous,a=old.parent.decide(direction.dose,"err","sq",g,flow,co,x,h,sol,s,f,previous,prior,True)
            theta=a["theta"]
            if arm=="mix":
                candidate=s+theta[:,None]*(f-s)
            elif arm in ("path","half"):
                rank,change,_=direction.adjustment(top,flow,sol,x,a,passive)
                dose=theta if arm=="path" else torch.full_like(theta,.5)
                candidate=old.settle(s,f,rank+change,dose)
                ops.check_mass(candidate,s,f,dose)
            else:
                candidate={"s":s,"f":f,"soft":soft}[arm]
            co.require_feasible(candidate)
            alpha=score(net,flow,g,co,sol,x,a,candidate,weights)
            y=x+alpha[:,None]*(candidate-x)
            torch.testing.assert_close(ops.tv(y,x),alpha*ops.tv(candidate,x),atol=3.e-12,rtol=0)
            actions.append(dict(h=h,alpha=alpha,theta=theta,proposal=candidate,s=s,f=f,
                                error=a["error"],move=ops.tv(y,x)))
            if t<14:
                prior=old.parent.realized_preview(flow,g,co,x,y,sol)
            x=y
    callback.remove()
    assert len(writes)==15
    ops.check_ledger(ledger,g.batch_size)
    d,err=source.ref.validate(dict(frames=frames,info=dict(ledger=ledger)),g,base,mask,
                              "N" if side=="N" else "D")
    d.update(ops.compress(actions))
    m=((d["Q"].abs()-flow.min+EPS)/flow.scale).masked_fill(~flow.cap,torch.inf).amin(2)
    assert torch.equal(d["ok"],m>=0)
    keep={k:d[k] for k in ("alpha","theta","move","ok","power")}
    keep.update(margin=m,gap=d["cap_deficit"].amax(2),net=ops.tv(x,d["x"][0]),
                initial=d["x"][0],proposed=ops.tv(d["proposal"],d["x"][:-1]))
    return d,keep,dict(cost=dict(ledger),fixes=len(fixes),residual=err,writes=len(writes))


@torch.no_grad()
def worker(job):
    arm,seed=job
    name=f"{arm}{seed}"
    torch.set_num_threads(1)
    file=CLOSED/(name+".json")
    if file.exists():
        assert read(file)["lock"]==lock() and read(file)["hash"]==sha(file.with_suffix(".npz"))
        return name,sha(file)
    net,meta,compact=archived(seed)
    groups,info=prev.get_graphs(300)
    data,detail={},{}
    with np.load(compact) as ref:
        for side in SIDES:
            prefix="300_"+side
            rec=meta["fields"][prefix]
            assert info["keys"]==rec["history"] and (side!="event" or info["events"]==rec["events"])
            start=perf_counter()
            d,k,account=run(net,*groups[side],side,arm)
            account["seconds"]=perf_counter()-start
            np.testing.assert_array_equal(k["initial"].numpy(),ref[prefix+"/x0"])
            if arm=="path":
                for key,field in [("power","power_t"),("alpha","alpha"),("margin","margin"),
                                  ("theta","theta"),("move","moves"),("ok","ok")]:
                    np.testing.assert_allclose(k[key].numpy(),ref[prefix+"/"+field],rtol=1.e-9,atol=1.e-10)
                np.testing.assert_allclose(d["x"][-1].numpy(),ref[prefix+"/x15"],rtol=1.e-9,atol=1.e-12)
            account["raw"]=write(RAW/(name+"_"+side+".npz"),d)
            detail[side]=account
            data.update({side+"/"+key:v for key,v in k.items()})
            del d,k
            print(f"checked {name} {side}",flush=True)
    assert state(net.state_dict())==meta["full"]
    save(file,dict(lock=lock(),detail=detail,weight=meta["full"],hash=write(file.with_suffix(".npz"),data)))
    return name,sha(file)


if __name__=="__main__":
    torch.set_num_threads(1)
    RAW.mkdir(exist_ok=True)
    CLOSED.mkdir(exist_ok=True)
    assert not (CLOSED/"complete.json").exists()
    with ProcessPoolExecutor(12) as pool:
        done=dict(pool.map(worker,[(k,i) for k in NAMES for i in range(2)]))
    for k,h in done.items():
        path=CLOSED/(k+".json")
        assert sha(path)==h and sha(path.with_suffix(".npz"))==read(path)["hash"]
        for side,rec in read(path)["detail"].items():
            assert rec["raw"]==sha(RAW/(k+"_"+side+".npz"))
    save(CLOSED/"complete.json",dict(lock=lock(),jobs=done))
    print("CLOSED",sha(CLOSED/"complete.json"),flush=True)

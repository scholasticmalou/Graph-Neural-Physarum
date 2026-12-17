"""Run sealed X22 on exactly the X20 panels, with the original physical audit."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from p2_x22_model import BASE, TRAIN, OUT, FULL, original, read, save, sha, state, torch
from p2_x22_fit import training_lock, load

np = original.np


def contract():
    done = TRAIN / "sealed.json"
    proof = read(done)
    assert proof["lock"] == training_lock() and set(proof["jobs"]) == {"joint0", "joint1"}
    for key,h in proof["jobs"].items():
        assert sha(TRAIN / key / "done.json") == h
    return dict(lock=proof["lock"], seal=sha(done), code=sha(Path(__file__)))


@torch.no_grad()
def evaluate(task):
    torch.set_num_threads(1)
    seed,part=task
    key=f"joint{seed}_{part}"
    sig=contract()
    dest=OUT/(key+".json")
    if dest.exists():
        assert read(dest)["lock"]==sig and read(dest)["hash"]==sha(dest.with_suffix(".npz"))
        return key,sha(dest)
    net=load(seed)
    initial=state(net.state_dict())
    parent=original.OUT/f"direct{seed}_{part}.json"
    assert sha(parent)==read(original.OUT/"complete.json")["jobs"][parent.stem]
    info=read(parent)
    assert sha(parent.with_suffix(".npz"))==info["hash"]
    fields, pack={},{}
    with np.load(parent.with_suffix(".npz")) as baseline:
        for tag in (original.prev.TAGS[:-1] if part=="small" else (300,)):
            graphs, ids=original.prev.get_graphs(tag)
            for side,(g,base,occ) in graphs.items():
                if part not in ("small",side):
                    continue
                block=f"{tag}_{side}"
                prev=info["fields"][block]
                assert ids["keys"]==prev["history"]
                assert side!="event" or ids["events"]==prev["events"]
                writes=[]
                handle=net.fixed["base"].core.memory.register_forward_hook(lambda *a:writes.append(1))
                tic=perf_counter()
                try:
                    with patch.object(original.old.parent,"projections",side_effect=AssertionError("old E")), \
                         patch.object(original.Price,"apply",side_effect=AssertionError("single price")):
                        r=net(g,occ,True)
                finally:
                    handle.remove()
                duration=perf_counter()-tic
                assert len(writes)==15
                raw,data,residual=original.audit(net,r,g,base,occ,side)
                for k in ("x0","initial_s","initial_f"):
                    np.testing.assert_allclose(data[k].numpy(),baseline[block+"/"+k],atol=2e-12,rtol=0)
                for k in ("power_t","context","margin"):
                    np.testing.assert_allclose(data[k][0].numpy(),baseline[block+"/"+k][0],rtol=1e-8,atol=1e-8)
                file=FULL/(key+"_"+block+".npz")
                fields[block]=dict(n=g.batch_size,history=prev["history"],events=prev["events"],
                    raw=original.write(file,raw),seconds=duration,peak=residual,fixes=r["info"]["fixes"],
                    writes=len(writes),calls=r["info"]["ledger"])
                pack.update({block+"/"+k:v for k,v in data.items()})
                del r,raw,data
                print("verified",key,block,flush=True)
    assert state(net.state_dict())==initial and fields.keys()==info["fields"].keys()
    save(dest,dict(lock=sig,weight=initial,head=state(net.head.state_dict()),
                   frozen=state(net.fixed.state_dict()),fields=fields,hash=original.write(dest.with_suffix(".npz"),pack)))
    return key, sha(dest)


if __name__=="__main__":
    torch.set_num_threads(1)
    sig=contract()
    for folder in (OUT,FULL):
        folder.mkdir(exist_ok=True)
    complete=OUT/"complete.json"
    assert not complete.exists()
    with ProcessPoolExecutor(8) as pool:
        jobs=dict(pool.map(evaluate,original.TASKS))
    rows=blocks=0
    for name,h in jobs.items():
        file=OUT/(name+".json")
        assert sha(file)==h and read(file)["hash"]==sha(file.with_suffix(".npz"))
        for block,entry in read(file)["fields"].items():
            assert sha(FULL/(name+"_"+block+".npz"))==entry["raw"]
            rows+=entry["n"]
            blocks+=1
    assert sig==contract() and blocks==30 and rows==894
    save(complete,dict(lock=sig,jobs=jobs))
    print("VERIFIED",sha(complete),flush=True)

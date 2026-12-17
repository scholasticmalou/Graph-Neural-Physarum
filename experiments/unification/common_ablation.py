"""U7. Suppress only the drive logit increment; keep both input fields and all ledgers."""
import sys, os, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import torch
import numpy as np
from contextlib import nullcontext

ROOT=Path(__file__).resolve().parent
O=ROOT/"out"
sys.path.insert(0,os.environ["GENFP_U5"])
from common_switch import (records, ops, U2, U3, load, digest, certificate, thermal_inputs, minimum)


def pins():
    return [*certificate(),digest(Path(__file__)),digest(ROOT/"GENFP_U7_DRIVE_ABLATION_2026-12-16.md")]


@torch.no_grad()
def job(item):
    i,fam,part,lock=item
    key=f"{fam}{i:03d}"
    path=O/f"{key}.json"
    if path.exists():
        log=json.loads(path.read_text())
        assert log["lock"]==lock and log["data"]==digest(path.with_suffix(".npz"))
        return key,digest(path)
    info,packet=[],{}
    with (ops.count() if fam=="micro" else nullcontext({})) as meter:
        for ds,seed,label,original,ok in records(fam,i,part):
            tic=time.perf_counter()
            net=load("local",seed)
            net.drive.register_forward_hook(lambda _,args,output:torch.zeros_like(output))
            prefix=f"{label}/{seed}/"
            x=ds.x
            np.testing.assert_allclose(original[0],x,atol=1e-13,rtol=0)
            ds.count.clear()
            hist=None
            log=[]
            bill=np.zeros(3,dtype=np.int64)
            for t in range(16):
                eq,j=ds.solve(x,t<15)
                m=minimum(eq.service.margin(eq.state,True),eq.service.mask)
                log.append(dict(x=x,cost=j,margin=m))
                if t!=15:
                    x,hist,_=net(eq,ds.co,x,hist)
                    ds.co.require_feasible(x)
                    c=eq.response.calls
                    bill+=[c["forward"],c["transpose"],c["reference"]]
            assert bill[0]==60*len(x) and bill[1]==30*len(x) and ds.count["loaded"]==16*len(x)
            ledger=dict(ds.count)
            ds.count.clear()
            for k in log[0]:
                packet[prefix+k]=torch.stack([t[k] for t in log]).numpy()
            if label.endswith("head100"):
                np.testing.assert_array_equal(original,packet[prefix+"x"])
            a,b=log[1]["x"],torch.from_numpy(original[1])
            def moved(y):
                return .5*(y-ds.x).abs().sum(1)
            mass=torch.minimum(moved(a),moved(b))
            for arm,y in (("ablated",a),("original",b)):
                w=mass/moved(y).clamp_min(1.e-18)
                z=ds.x+w[:,None]*(y-ds.x)
                torch.testing.assert_close(moved(z),mass,rtol=1e-9,atol=1e-12)
                ds.co.require_feasible(z)
                eq,j=ds.solve(z,False)
                packet[prefix+"tv_"+arm]=moved(y).numpy()
                packet[prefix+"j_"+arm]=j.numpy()
                packet[prefix+"ok_"+arm]=(eq.service.margin(eq.state,True)>=0).all(1).numpy()
            assert ds.count["loaded"]==2*len(x)
            info.append(dict(label=label,seed=seed,keys=ds.keys,ledger=ledger,offline=dict(ds.count),
                             response=bill.tolist(),seconds=time.perf_counter()-tic))
    np.savez_compressed(path.with_suffix(".npz"),**packet)
    path.write_text(json.dumps(dict(lock=lock,data=digest(path.with_suffix(".npz")),sets=info,ops=dict(meter))))
    if i%30==0:
        print(key,"PASS",flush=True)
    return key,digest(path)


if __name__=="__main__":
    torch.set_num_threads(1)
    O.mkdir(exist_ok=True)
    lock=pins()
    tags=["id_24","ood_42",42,150,64]
    matrix=[("elec",(n,g,m)) for n in (24,64) for g in (.5,1.5) for m in ("D","N","M")]
    matrix+=[("water",(n,h)) for n in (22,42) for h in (100,85)]
    matrix+=[("heat",parts) for parts in thermal_inputs()]
    tasks=[(i,family,p,lock) for i,(family,p) in enumerate(matrix) if family!="elec" or p[-1]=="M"]
    tasks=[(j,"micro",(t,s),lock) for j,(t,s) in enumerate((t,s) for t in tags for s in (0,1))]+tasks
    with ProcessPoolExecutor(10) as pool:
        logs=dict(pool.map(job,tasks))
    assert len(logs)==210 and lock==pins()
    (O/"complete.json").write_text(json.dumps(dict(lock=lock,logs=logs)))
    print("PASS",digest(O/"complete.json"))

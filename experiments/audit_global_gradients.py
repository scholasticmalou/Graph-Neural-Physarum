"""Sum gradients across all 64 graphs before computing the cosine."""
import json
from pathlib import Path
import sys
from time import monotonic, sleep
import torch

from train_global_service import model,u

EPOCHS=(0,3,6,9,12)
TASKS=("nominal","loose","tight","wide")


def compute(arm,s,task):
    block=u.a.blocks("train")[1]
    normal=u.c.normal("train")[1]
    f=Path(f"cache/{s}_1.pt" if task=="loose" else f"previous/cache/{s}_1_{task}.pt")
    target=torch.load(f,weights_only=True)["y"]
    start=monotonic()
    for ep in EPOCHS:
        file=Path(f"out/{arm}{s}/e{ep}.pt")
        while not file.exists():
            if monotonic()-start>1800:
                raise RuntimeError(file)
            sleep(2)
        if ep==12:
            while not (file.parent/"manifest.json").exists():
                sleep(1)
        m=model(arm,s,ep)
        state=u.a.sha256_tensors(m.state_dict())
        for mode in ("active","fixed"):
            if mode=="fixed" and (task=="loose" or ep not in (0,12)):
                continue
            m.zero_grad(set_to_none=True)
            total=0.
            for ids in torch.arange(64).split(8):
                if task=="nominal":
                    batch=u.t.nominal(normal,ids)
                elif task=="loose":
                    old,_,x0,x=u.a.case(block,ids,"tight")
                    batch=old,old,x0,x
                else:
                    batch=u.a.case(block,ids,task)
                if mode=="fixed":
                    loss=u.t.loss_for(m,"path",batch)[0]
                else:
                    if task=="loose":
                        path=u.t.steps(m,"path",*batch)[0]
                        graph=batch[1]
                        result=u.a.water_score(path[-1],u.a.ADAPTER.coordinates(graph),graph,u.a.ADAPTER)["total"]
                    else:
                        result=u.c.result(m,batch)
                    loss=u.c.excess(result,target[ids]).mean()
                (loss/8).backward()
                total+=loss.item()/8
            def pack(named):
                return torch.cat([p.grad.reshape(-1) if p.grad is not None else torch.zeros_like(p).flatten()
                                  for k,p in named])
            backbone=pack([(k,p) for k,p in m.named_parameters() if not k.startswith("global_service.")])
            grad=pack(m.named_parameters())
            assert torch.isfinite(grad).all() and torch.equal(backbone,grad[:len(backbone)])
            torch.save(dict(g=grad,body=len(backbone),loss=total,sha=state),f"grad/{arm}{s}_{task}_{ep}_{mode}.pt")
            print(arm,s,task,ep,mode,total,float(grad.norm()),flush=True)


def summarize():
    results={}
    for arm in ("pair","global"):
        for s in (0,1):
            for ep in EPOCHS:
                for mode in ("active","fixed"):
                    if mode=="fixed" and ep not in (0,12):
                        continue
                    records={t:torch.load(f"grad/{arm}{s}_{t}_{ep}_{mode}.pt",weights_only=True)
                             for t in TASKS if mode=="active" or t!="loose"}
                    state=u.a.sha256_tensors(model(arm,s,ep).state_dict())
                    assert all(r["sha"]==state for r in records.values())
                    n=records["nominal"]["body"]
                    for x in ("nominal","loose"):
                        if x not in records:
                            continue
                        for y in ("tight","wide"):
                            rec={}
                            for subset,l in (("body",n),("full",None)):
                                a,b=[records[k]["g"][:l].double() for k in (x,y)]
                                denom=a.norm()*b.norm()
                                rec[subset]=dict(norms=[float(a.norm()),float(b.norm())],
                                                 cos=float((a@b)/denom) if denom>0 else None)
                            results[f"{arm}{s}/{ep}/{mode}/{x}/{y}"]=rec
    Path("cosines.json").write_text(json.dumps(results,allow_nan=False))
    print("checked",len(results))


if __name__=="__main__":
    torch.set_num_threads(1)
    u.a.enable_strict_determinism(0)
    if sys.argv[1]=="summary":
        summarize()
    else:
        compute(sys.argv[1],int(sys.argv[2]),sys.argv[3])

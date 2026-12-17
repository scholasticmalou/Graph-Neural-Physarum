"""Check frozen, full-training-set directions, accumulated before normalization."""
from pathlib import Path
import json
import sys

import torch
from audit_pressure_alignment import a,t,restore


def full_gradient(arm,seed,head,mode):
    model=restore(arm,seed)
    block=a.blocks("train")[head]
    normal=t.verify_panels(Path("panels.pt"),"cpu")[0]["train"][head]
    gradients=[]
    for side in (0,1):
        model.zero_grad(set_to_none=True)
        groups=torch.arange(64).split(8)
        for ids in groups:
            batch=a.case(block,ids,mode) if side==0 else t.nominal(normal,ids)
            loss,_=t.loss_for(model,"path",batch)
            (loss/len(groups)).backward()
        gradients.append(torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros_like(p).flatten()
                                    for p in model.parameters()]))
    u,v=gradients
    return dict(arm=arm,seed=seed,head=head,mode=mode,challenge=float(u.norm()),normal=float(v.norm()),
                cosine=float(u@v/(u.norm()*v.norm())))


if __name__=="__main__":
    n=int(sys.argv[1])
    torch.set_num_threads(1)
    a.enable_strict_determinism(0)
    jobs=[(arm,s,h,mode) for arm in ("w1","path") for s in (0,1) for h in (0,1) for mode in ("tight","wide")]
    assert 36<=n<52
    result=full_gradient(*jobs[n-36])
    Path(f"audit/{n}.json").write_text(json.dumps(result,allow_nan=False))
    print("verified",n)

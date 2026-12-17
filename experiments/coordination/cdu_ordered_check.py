"""Validate the fused sparse kernel in forward, backward, and multi-step training."""
from pathlib import Path
import os
from unittest.mock import patch

import torch
import cdu_accel_check as check
from cdu_accel import strict,p
from cdu_ordered_messages import ordered,NeighborSum,index


def kernel_gate():
    torch.manual_seed(712)
    errors=[]
    for d in (2,3,256):
        x=torch.randn(230, d,device="cuda",requires_grad=True)
        edge=torch.randint(0,214,(2,1267),device="cuda")
        a,b=edge
        w=torch.rand(len(a),device="cuda")
        v=torch.randn_like(x)
        forward,reverse=index(a,b,w,len(x)),index(b,a,w,len(x))
        y=NeighborSum.apply(x,forward,reverse)
        z=torch.zeros_like(x).scatter_add_(0,b[:,None].expand(-1,d),x.index_select(0,a)*w[:,None])
        gx=torch.autograd.grad(y,x,v)[0]
        gz=torch.autograd.grad(z,x,v)[0]
        e=dict(width=d,forward=float((y-z).abs().max()),backward=float((gx-gz).abs().max()))
        print(e,flush=True)
        assert torch.equal(y,z) and torch.equal(gx,gz)
        errors.append(e)
    return errors


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert __debug__ and os.environ["CUBLAS_WORKSPACE_CONFIG"]==":4096:8"
    p.wandb.log=lambda *a,**k:None
    strict.STAMP=strict.checked_inputs()
    log=dict(stamp=strict.STAMP,checkpoint=p.sha(check.PIN),kernel=kernel_gate(),
             files={name:p.sha(Path(__file__).with_name(name+".py"))
                    for name in ("cdu_ordered_check","cdu_ordered_messages","cdu_accel","cdu_accel_check")})
    data=torch.load(strict.OUT/"data.json",weights_only=False,map_location="cpu")["train"]
    assert all(torch.equal(v.transmitters_index,torch.arange(100)) for v in data)
    for mode,count in (("primal",3),("dual",2)):
        base=check.run(None,mode,data,count)
        with patch.object(check,"accelerated",lambda path:ordered()):
            fast=check.run("ordered",mode,data,count)
        result=check.compare(fast,base)
        result["baseline"]=[r["seconds"] for r in base]
        log[mode]=result
        print(mode,result,flush=True)
        strict.atomic(check.FAST/"fused.json",log)
        assert result["passed"]


if __name__=="__main__":
    main()

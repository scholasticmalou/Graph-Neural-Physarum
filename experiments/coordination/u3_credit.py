"""Adjoint amplification at fixed training states, before and after detaching observations."""
from pathlib import Path
from unittest.mock import patch
import sys
import json
import torch
import u1_transport as tr
import u3_run as run
from src.genfp.aligned import AlignedPolicy
import src.genfp.aligned as impl


def trace(net,ds,task,cut):
    acts=[]
    def hook(module,args,out):
        acts.append(out[2])
    handle=net.register_forward_hook(hook)
    base=impl.features
    with patch.object(impl,'features',lambda f,b:base(f,b).detach() if cut else base(f,b)):
        loss,states=tr.rollout(net,ds,task)
    handle.remove()
    grads=torch.autograd.grad(loss,[o['use'] for o in acts]+list(net.parameters()),allow_unused=True)
    directions=torch.stack(grads[:15])
    params=torch.cat([g.flatten() for g in grads[15:] if g is not None])
    return states[0].detach(),directions,params,acts[0]


def examine():
    data=list(tr.batches('micro',0,0))
    result={}
    for s in range(2):
        net=AlignedPolicy().double()
        net.load_state_dict(torch.load(Path(sys.argv[2])/f'micro_{s}.pt',weights_only=True)['weights'])
        rows=[]
        for ds,task in data:
            x,g,p,o=trace(net,ds,task,False)
            y,h,q,_=trace(net,ds,task,True)
            assert torch.equal(x,y)
            rows.append([g[0].norm().item(),g[-1].norm().item(),h[0].norm().item(),p.norm().item(),
                         q.norm().item(),torch.cosine_similarity(p,q,dim=0).item(),
                         float(o['v'].detach().mean()),float(o['w'].detach().mean())])
        result[s]=rows
        print(s,torch.tensor(rows).median(0).values.tolist())
    (Path(sys.argv[2])/'credit.json').write_text(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    tr.mi.BASE=Path(sys.argv[1])/'split'
    with patch.object(tr,'frame',run.implicit(tr.frame)):
        examine()

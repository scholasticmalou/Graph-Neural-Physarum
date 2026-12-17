"""Matched conditional service training, using the original Pair data and losses."""
from pathlib import Path
import sys
import time
import resource
import torch

from train_global_convergence import cost_loss, rate
from train_conditional_helpers import *
from src.hanoi_hydraulics import track_gga_calls


def optimizer(m):
    inherited = ('body.', 'output.') if m.direct else ('body.',)
    body = [p for name,p in m.named_parameters() if name.startswith(inherited)]
    other = [p for name,p in m.named_parameters() if p.requires_grad and not name.startswith(inherited)]
    assert sum(p.numel() for p in other)==(757 if m.direct else 789)
    assert not any(p.requires_grad for p in m.base.parameters())
    return torch.optim.AdamW([dict(params=body),dict(params=other,lr=.0025)],
                             lr=a.LR,weight_decay=a.WEIGHT_DECAY)


def update(m,opt):
    stats={}
    for name,p in m.named_parameters():
        if p.grad is None:
            continue
        if not p.grad.count_nonzero():
            p.grad=None
            continue
        assert not name.startswith('base.')
        stats[name]=float(p.grad.norm())
    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),a.GRAD_CLIP,error_if_nonfinite=True)
    opt.step()
    return dict(norm=float(norm),grads=stats)


def train(arm,s):
    for gate in ('gate_cpu','gate_cuda','coverage','edge/lock'):
        assert e.read(Path(gate+'.json'))['verified']
    env=a.enable_strict_determinism(3+100*s)
    root=Path(f'out/{arm}{s}')
    root.mkdir()
    m=make(arm,s)
    stamp=a.sha256_tensors(m.base.state_dict())
    refs={}
    for h in (0,1):
        for task in ('nominal','loose','wide','tight'):
            p=Path(f'cache/{s}_{h}.pt' if task=='loose' else f'previous/cache/{s}_{h}_{task}.pt')
            data=torch.load(p,weights_only=True)
            assert data['model']==STAMP['weights'][('w1' if task in ('loose','nominal') else 'margin')+str(s)]
            refs[h,task]=data['y']
    opt=optimizer(m)
    history=[]
    logs=[]
    m.sink=logs.append
    blocks=a.blocks('train')
    normals=u.c.normal('train')
    torch.save(m.state_dict(),root/'e0.pt')
    tic=time.monotonic()
    with track_gga_calls() as calls:
        for i,(task,ids,nom,h) in enumerate(schedule(s)):
            opt.zero_grad(set_to_none=True)
            opt.param_groups[1]['lr']=rate(i)
            terms=u.terms(m,u.twins(blocks[h],ids,ids,task),refs[h,task][ids],
                          refs[h,'loose'][ids],False,cost_loss=cost_loss)
            (terms.sum()/3).backward()
            assert len(logs)==20
            cov=coverage(logs)
            logs.clear()
            normal=cost_loss(u.c.result(m,u.t.nominal(normals[h],nom)),refs[h,'nominal'][nom]).mean()
            silent=not any(r['l'].any() for r in logs)
            before=[p.grad.clone() if p.grad is not None else None for p in m.parameters()] if silent else []
            (normal/3).backward()
            if silent:
                assert all(torch.equal(z,p.grad) if z is not None else p.grad is None or not p.grad.any()
                           for z,p in zip(before,m.parameters()))
            logs.clear()
            history.append(dict(task=task,head=h,ids=ids.tolist(),nom=nom.tolist(),lr=rate(i),
                                terms=terms.detach().tolist(),normal=float(normal.detach()),silent=silent,
                                coverage=cov,**update(m,opt)))
            if (i+1)%16==0:
                ep=(i+1)//16
                assert stamp==a.sha256_tensors(m.base.state_dict())
                torch.save(m.state_dict(),root/f'e{ep}.pt')
                write_result(root/'history.json',history)
                print(arm,s,ep,round(time.monotonic()-tic,1),flush=True)
    assert calls.nominal_calls==14208 and calls.other_calls==6720 and calls.n1_calls==0
    write_result(root/'manifest.json',dict(arm=arm,seed=s,env=env,base=stamp,calls=calls.to_dict(),
        trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),
        fixed=sum(p.numel() for p in m.base.parameters()),seconds=time.monotonic()-tic,
        peak_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        initial=digest(root/'e0.pt'),weights=digest(root/'e24.pt'),history=digest(root/'history.json')))


if __name__=='__main__':
    torch.set_num_threads(1)
    train(sys.argv[1],int(sys.argv[2]))

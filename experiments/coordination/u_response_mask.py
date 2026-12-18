"""Coefficient masks on validation only. The price and GRU features remain available."""
import sys
from pathlib import Path
import json
from unittest.mock import patch
import torch
import numpy as np
from src.genfp.resource_frames import lp,transport
from src.genfp.aligned import AlignedPolicy
import u3_run as run


def read(path,task,seed,rows):
    f=path/f'{task}_{seed}.pt'
    assert run.lp.sha(f)==json.loads(f.with_suffix('.json').read_text())['sha']
    m=AlignedPolicy().double()
    m.load_state_dict(torch.load(f,map_location='cpu',weights_only=True)['weights'])
    for r in rows:
        m.read[-1].weight[r].zero_()
        m.read[-1].bias[r].zero_()
    return m


def micro(path):
    import u1_transport as t
    t.mi.BASE=Path(sys.argv[2])/'split'
    data=t.mi.unpack('micro_val')
    n=len(data['count'])
    ids=torch.arange(n)
    bad=(data['count']>0).nonzero().flatten()
    result={}
    for controlled in (False,True):
        for injury in (0,1):
            idx=bad if injury else ids
            ds,task=t.mi.micro(data,idx,torch.full_like(idx,controlled,dtype=torch.bool),torch.full_like(idx,injury))
            for seed in range(2):
                for mode,rows in [('full',()),('no_cost',(1,)),('no_current',(2,)),('neither',(1,2))]:
                    m=read(path,'micro',seed,rows)
                    with patch.object(t,'frame',transport):
                        _,(xx,j,margin,success)=t.rollout(m,ds,task)
                    if mode=='full':
                        with patch.object(t,'frame',run.implicit(t.frame)):
                            ref=t.rollout(m,ds,task)[1][0]
                        torch.testing.assert_close(xx,ref,atol=1e-12,rtol=0.)
                    result[f'{int(controlled)}_{injury}_{seed}_{mode}']=torch.stack((j,margin,success),2).numpy()
    np.savez_compressed(path/'masks.npz',**result)


def packing(path):
    result={}
    for task in run.lp.TASKS:
        inputs,opt=run.lp.panels(task,'cpu','valid')
        for seed in range(2):
            for k,mask in [('full',()),('no_current',(2,))]:
                m=read(path,task,seed,mask)
                with patch.object(run.mx,'lp',lp):
                    gap,y=run.lp.quality(m,inputs,opt)
                if not mask:
                    with patch.object(run.mx,'lp',run.ray):
                        ref=run.lp.quality(m,inputs,opt)[1]
                    np.testing.assert_allclose(y,ref,atol=1e-12,rtol=0.)
                result[f'{task}_{seed}_{k}']=gap
    np.savez_compressed(path/'ray_masks.npz',**result)


if __name__=='__main__':
    torch.set_num_threads(1)
    with torch.no_grad():
        (packing if sys.argv[2]=='lp' else micro)(Path(sys.argv[1]))

"""Separate global token strength from the state carried in that token."""
import json
import sys
from unittest.mock import patch
import numpy as np
import torch
import c8_global as g
from c6_audit import measure


@torch.no_grad()
def run(seed):
    torch.set_num_threads(1)
    d=np.load('held/draws.npz')
    sel=d['stage']==0
    bank=d['h'][d['ids']]
    h=torch.from_numpy(bank).cuda()
    x=torch.from_numpy(d['p']).cuda()
    name=f'global_equal_{seed}'
    net=g.make(seed,'global_equal','cuda',g.c.inputs())
    net.load_state_dict(torch.load(g.ROOT/(name+'.pt'),weights_only=True,map_location='cpu')['net'])
    net.eval()
    token=g.token
    result={}
    for mode in ('strength','content'):
        def select(o,e,w):
            live=token(o,e,w)
            avg=net.message.fixed.expand_as(live)
            if mode=='strength':
                return torch.cat([avg[:,:7],live[:,7:]],1)
            if mode=='content':
                return torch.cat([live[:,:7],avg[:,7:]],1)
        with patch.object(g,'token',select):
            chunks=[g.forward(net,i,p,True,trace=True) for i,p in zip(h.split(96),x.split(96))]
        y,log=[torch.cat(a).cpu().numpy() for a in zip(*chunks)]
        assert log[:,:,[0,4]].max()<1e-9
        s=measure(bank,y)
        result[mode]=s
        print(seed,mode,float(log[sel,:,1].mean()),flush=True)
    np.savez_compressed(g.ROOT/f'token{seed}.npz',**result)


if __name__=='__main__':
    run(int(sys.argv[1]))

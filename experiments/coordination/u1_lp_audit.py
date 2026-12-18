"""Validation-only: is fixed-probe pricing useful and stable on a moving bottleneck?"""
import torch
import numpy as np
from src.genfp.coordination import prices,ResourcePolicy
from u1_matrix import lp
from u1_train import ROOT,panels,TASKS


@torch.no_grad()
def main():
    for name in TASKS:
        (a,r,c,s),opt=panels(name,'cuda','valid')
        for seed in (0,1):
            net=ResourcePolicy().cuda().double()
            net.load_state_dict(torch.load(ROOT/f'{name}_{seed}.pt',map_location='cpu',weights_only=True)['weights'])
            for arm in ['post','now','avg']:
                state=old=None
                x=c.double()/c.sum(1,True)
                stats=[]
                for i in range(16):
                    f,y=lp(a,r,c,x,s)
                    if arm=='now':
                        f.response=f.response*0
                    w,_=prices(f,torch.zeros_like(f.margin))
                    gap=(1-y.sum(1)/x.new_tensor(opt))*s
                    diff=w*0 if old is None else w-old
                    if arm=='avg' and old is not None:
                        w=(w+old)*.5
                        direct=f.pull
                        f.pull=lambda _:direct(w)
                    old=w
                    nxt,state,_=net(f,state)
                    stats.append(torch.stack((gap,1/w.square().sum(1),diff.abs().sum(1)/2,
                                              (nxt-x).abs().sum(1)/2),1))
                    x=nxt
                stats=torch.stack(stats)
                print(name,seed,arm,stats[:,:,0].min(0).values.mean().item(),
                      stats[1:].mean((0,1)).tolist(),flush=True)


if __name__=='__main__':
    main()

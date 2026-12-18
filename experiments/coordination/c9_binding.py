"""C9. Split attribution of prices at fixed causal prefixes vs complete trajectories."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from c5_sync import model, inputs, digest, Refresh, factors, settle, mv, credit, relay
from experiments.coordination.wireless_external import score

ROOT=Path(__file__).resolve().parent
MODES=('correct','anonymous','shift','zero','no_history','shift_history','shift_now')


def action(s,net,x,state,hidden,pending,mode):
    cap,plan,z=factors(s,x,state)
    m=state[2]
    req=s.u*state[0][:,:50]
    now=(-(m+z)/.01).softmax(1)+credit(m,z,req)
    delayed=relay(m,z,req,pending)
    if mode=='no_history':
        delayed=0*delayed
    if mode in ('shift','shift_history'):
        delayed=delayed.roll(1,1)
    if mode in ('shift','shift_now'):
        now=now.roll(1,1)
    w=now+delayed
    if mode=='anonymous':
        w=w.mean(1,True).expand_as(w)
    if mode=='zero':
        w=torch.zeros_like(w)
    b=mv(s.k.transpose(1,2),w)
    value,memory=net(s.inputs(x,state,plan,b),hidden)
    use=value.sigmoid()
    y,g=settle(x,m,s.u[...,None]*s.cross[:,:50],use,'B')
    return y,memory,(g*use*(-b).relu())[:,:50]


@torch.no_grad()
def main(old):
    torch.set_num_threads(1)
    lock=inputs()
    pin=json.loads((old/'gate.json').read_text())
    assert digest(Path('held/draws.npz'))==pin['panel']
    batch=np.load("held/draws.npz")
    h=batch['h'][batch['ids']]
    s=Refresh(torch.from_numpy(h).cuda())
    p=torch.from_numpy(batch['p']).cuda()
    out={}
    for seed in (0,1):
        net=model(seed,'cuda',lock)
        for mode in MODES:
            x,hidden,pending=p,None,p.new_zeros(len(p),50)
            path=[p]
            same=[]
            for _ in range(15):
                obs=s.observe(x)
                y,hnew,req=action(s,net,x,obs,hidden,pending,mode)
                if mode=='correct':
                    for other in MODES[1:]:
                        q=action(s,net,x,obs,hidden,pending,other)[0]
                        a,b=x-y,x-q
                        mass=torch.minimum(a.sum(1,True),b.sum(1,True))
                        def match(v):
                            return x-v*(mass/v.sum(1,True).clamp_min(1.e-30))
                        aa,bb=match(a),match(b)
                        assert (aa-bb).sum(1).abs().max()<1.e-9
                        both=[s.observe(t)[1] for t in (aa,bb)]
                        def fields(r):
                            gap=(1.5-r[:,:50]).relu()
                            return torch.stack((r.mean(1),gap.mean(1),gap.amax(1)),1)
                        same.append(torch.stack([fields(v) for v in both],1))
                x,hidden,pending=y,hnew,req
                path.append(x)
            y=torch.stack(path,1).cpu().numpy()
            if mode=='correct':
                out[f'prefix_{seed}']=torch.stack(same,1).reshape(len(p),15,len(MODES)-1,2,3).cpu().numpy()
            if mode in ('correct','no_history'):
                ref=old/f'B_net_{seed}_{int(mode=="correct")}.npy'
                assert digest(ref)==pin['models'][ref.stem]
                np.testing.assert_allclose(y,np.load(ref),rtol=0,atol=1e-10)
            delta=-np.diff(y,axis=1)
            assert delta.min()>-1.e-9 and delta.sum(2).max()<=10+1.e-9
            out[f'{mode}_{seed}']=score(h,y)
    np.savez_compressed(ROOT/'binding.npz',**out)
    (ROOT/'binding.json').write_text(json.dumps(dict(panel=pin['panel'],modes=MODES,
        sha=digest(ROOT/'binding.npz'),code=digest(Path(__file__)))))
    print('C9 passed',flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))

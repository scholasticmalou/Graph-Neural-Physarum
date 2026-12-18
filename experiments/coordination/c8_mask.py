"""C8 group replacements in the added C7 message branch only."""
from pathlib import Path
import sys
import json
from unittest.mock import patch
import torch
import numpy as np
import c7_equal as prev
from c7_equal import c,policy,forward
from c6_audit import measure

ROOT=Path(__file__).resolve().parent
MASKS=('111','011','101','110','001','100','010','000')


def alter(r,mask):
    flags=r.new_tensor([int(mask[0])]*4+[int(mask[1]),int(mask[2])])
    return torch.where(flags.bool(),r,r.mean(1,True))


def load(seed,lock,device):
    key=f'both_equal_{seed}'
    dst=prev.ROOT/(key+'.pt')
    meta=json.loads(dst.with_suffix('.json').read_text())
    assert c.digest(dst)==meta['sha']
    net=policy(seed,'both_equal',device,lock)
    net.load_state_dict(torch.load(dst,map_location='cpu',weights_only=True)['net'])
    return net.eval()


@torch.no_grad()
def probe(net,h,x,mask):
    same=[]
    index=0
    def record(mod,inputs,output):
        nonlocal index
        index+=1
        if mask=='111' and index in (1,7,15):
            o,r,e,w=inputs
            candidates.extend([mod.forward(o,alter(r,m),e,w) for m in MASKS])
    def change(mod,inputs):
        o,r,e,w=inputs
        return o,alter(r,mask),e,w
    candidates=[]
    def inspect(l,d,x,m,f,cap):
        z=original(l,d,x,m,f,cap)
        if candidates:
            eval_y=lambda t:c.settle(x,m,f,t.sigmoid(),'B')[0]
            base,actual=eval_y(l),eval_y(z)
            vals=[]
            for v in candidates:
                y=eval_y(original(l,v,x,m,f,cap))
                vals.append(torch.stack([(y-base).abs().sum(1)/2,(y-actual).abs().sum(1)/2],1))
            same.append(torch.stack(vals,1))
            candidates.clear()
        return z
    original=prev.equalize
    a=net.message.register_forward_pre_hook(change)
    b=net.message.register_forward_hook(record)
    with patch.object(prev,'equalize',inspect):
        y,log=forward(net,h,x,True,trace=True)
    a.remove()
    b.remove()
    return y,log,torch.stack(same,1) if same else None


if __name__=='__main__':
    torch.set_num_threads(1)
    seed=int(sys.argv[1])
    lock=c.inputs()
    net=load(seed,lock,'cuda')
    batch=np.load('held/draws.npz')
    assert c.digest(Path('held/draws.npz'))==json.loads((prev.ROOT/'audit.json').read_text())['panel']
    hh=batch['h'][batch['ids']]
    h,x=torch.from_numpy(hh).cuda(),torch.from_numpy(batch['p']).cuda()
    result={}
    for mask in MASKS:
        chunks=[probe(net,g,p,mask) for g,p in zip(h.split(96),x.split(96))]
        y,audit=[torch.cat(v).cpu().numpy() for v in list(zip(*chunks))[:2]]
        assert audit[:,:,[0,4]].max()<1e-9
        if mask=='111':
            ref=np.load(prev.ROOT/f'both_equal_{seed}.npy')
            np.testing.assert_allclose(y,ref,atol=1e-10,rtol=0)
            result['same']=torch.cat([t[2] for t in chunks]).cpu().numpy()
            assert result['same'][:,:,0,1].max()<1.e-10
        result[mask]=measure(hh,y)
        result['move'+mask]=audit[:,:,1]
        print(seed,mask,float(audit[:,:,1].mean()),flush=True)
    np.savez_compressed(ROOT/f'mask{seed}.npz',**result)

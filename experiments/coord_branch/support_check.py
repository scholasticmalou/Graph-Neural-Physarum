"""A controlled representation check, not a hydraulic trial or fitted-policy comparison."""
import json
from pathlib import Path
import torch
from train import model,net,ROOT,digest


def compare(m,v,cap):
    # One service, two equally weighted upstream pipes. Freeze the recipient's own inputs.
    route = torch.tensor([[[[.5,.5]]]],dtype=torch.double)
    mix,point = net.messages((route,torch.zeros_like(route)),torch.ones(1,1,1,dtype=v.dtype),cap)
    pack = dict(features=v,mix=mix,point=point,gate=torch.ones(1,1,dtype=v.dtype))
    return float(m.preference(pack)[0,0]),(mix@m.support(v)[:,None])[0,0,0]


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    ckpt = json.loads((ROOT/'locked.json').read_text())
    result = {}
    for s in (0,1):
        m = model('coord',s)
        path = ROOT/f'coord{s}'/'e12.pt'
        assert digest(path)==ckpt['trials'][f'coord{s}']['file']
        m.load_state_dict(torch.load(path,weights_only=True))
        v = torch.zeros((1,2,56),dtype=torch.double)
        v[:,:,53] = 1.
        cap = v[:,:,53]
        a,p = compare(m,v,cap)
        off = v.clone()
        off[0,1,53] = 0.
        b,q = compare(m,off,off[:,:,53])
        assert torch.equal(p,q) and a==b
        other = v.clone()
        other[0,1,0:32] = torch.linspace(-1.,1.,32)
        changed,z = compare(m,other,cap)
        assert float((z-p).abs().max())>1.e-10 and abs(changed-a)>1.e-12
        result[s] = dict(two=a,one=b,different=changed,channel_gap=float((q-p).abs().max()))
    (ROOT/'support_check.json').write_text(json.dumps(result,indent=1))
    print(result)


if __name__=='__main__':
    main()

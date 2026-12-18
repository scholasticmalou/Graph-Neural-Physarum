"""Zero-extension is a strict forward inclusion, not a new wireless training result."""
import json
import numpy as np
import torch
import u1_wireless as radio
import u3_run as run


def check():
    torch.set_num_threads(1)
    radio.wireless=run.air
    batch=np.load('held/draws.npz')
    base=run.ROOT
    gate=json.loads((base/'binding.json').read_text())
    assert radio.digest(radio.Path('held/draws.npz'))==gate['panel']
    result={}
    for seed in (0,1):
        old=run.ResourcePolicy().double()
        old.load_state_dict(torch.load(base/f'wireless_{seed}.pt',weights_only=True,map_location='cpu'))
        actor=run.AlignedPolicy().double()
        actor.lift(old)
        assert not actor.read[-1].weight[1:].count_nonzero()
        H=torch.from_numpy(batch['h'][batch['ids']])
        X=torch.from_numpy(batch['p'])
        err=0.
        with torch.no_grad():
            for h,x in zip(H.split(32),X.split(32)):
                z=radio.run(actor,h,x,'full')
                ref=radio.run(old,h,x,'full')
                err=max(err,float((z-ref).abs().max()))
                torch.testing.assert_close(z,ref,atol=1e-9,rtol=0.)
        h,x=H[:8],X[:8].requires_grad_()
        f,r=run.air(h,x)
        slope,=torch.autograd.grad(-r.sum()*np.log(2.),x)
        torch.testing.assert_close(slope,f.cost_slope)
        fpath=base/f'air_{seed}.pt'
        torch.save(actor.state_dict(),fpath)
        result[seed]=dict(maxerr=err,sha=radio.digest(fpath),n=len(H))
    print(result)
    (base/'air.json').write_text(json.dumps(result))


if __name__=='__main__':
    check()

"""Sealed C7 replay; compare normal, object shift and output constraint switch."""
import json
from pathlib import Path
import time
import sys
import torch
import numpy as np

from c7_equal import ROOT,ARMS,c,policy,forward
from c6_audit import measure


@torch.no_grad()
def main():
    lock=c.inputs()
    sig=json.loads((ROOT/'gate.json').read_text())['sig']
    assert sig==[c.digest(ROOT/'c7_equal.py'),c.digest(Path(c.__file__)),
                 c.digest(Path(sys.modules['c5_sync'].__file__))]
    old=Path(sys.argv[1])
    gate=json.loads((old/'gate.json').read_text())
    assert gate['panel']==c.digest(Path("held/draws.npz"))
    for seed in (0,1):
        for arm in ARMS:
            dst=ROOT/f'{arm}_{seed}.pt'
            record=json.loads(dst.with_suffix('.json').read_text())
            assert record['cfg']['code']==sig and len(record['rows'])==6
            assert c.digest(dst)==record['sha']
    data=np.load('held/draws.npz')
    h=data['h'][data['ids']]
    bank=torch.from_numpy(h).cuda()
    start=torch.from_numpy(data['p']).cuda()
    cases=data['stage']==0
    scores={}
    stats={}
    for seed in (0,1):
        ref=old/f"B_net_{seed}_1.npy"
        assert c.digest(ref)==gate['models'][ref.stem]
        initial=np.load(ref)
        scores[f'frozen_{seed}']=measure(h,initial)
        for arm in ARMS:
            key=f'{arm}_{seed}'
            net=policy(seed,arm,'cuda',lock)
            ck=torch.load(ROOT/(key+'.pt'),map_location='cpu',weights_only=True)
            for k,v in net.state_dict().items():
                if not k.startswith('message.'):
                    assert torch.equal(v.cpu(),ck['net'][k])
            net.load_state_dict(ck['net'])
            net.eval()
            for variant in ('normal','shift','switch','mute'):
                eq=arm.endswith('equal')!=(variant=='switch')
                name=key if variant=='normal' else key+'_'+variant
                torch.cuda.synchronize()
                tick=time.perf_counter()
                parts=[forward(net,g,x,eq,variant,True) for g,x in zip(bank.split(96),start.split(96))]
                p,audit=[torch.cat(values).cpu().numpy() for values in zip(*parts)]
                seconds=time.perf_counter()-tick
                assert np.array_equal(p[:,0],data['p'])
                if eq:
                    assert audit[:,:,[0,4]].max()<1e-9
                if variant=='mute':
                    np.testing.assert_allclose(initial,p,atol=1.e-8,rtol=1.e-8)
                    continue
                scores[name]=measure(h,p)
                log=audit[cases]
                stats[name]=dict(seconds=seconds,max_gap=float(audit[:,:,0].max()),
                         max_raw=float(audit[:,:,4].max()),avg_gap=float(log[:,:,0].mean()),
                         redis=float(log[:,:,1].mean()),amount=float(log[:,:,2].sum(1).mean()),
                         changed=float((log[:,:,1]>1.e-6).mean()),
                         top=float(log[:,:,3].mean()))
                if variant=='normal':
                    path=ROOT/(name+'.npy')
                    np.save(path,p)
                    stats[name]['sha']=c.digest(path)
                print(name,seconds,flush=True)
    dest=ROOT/'scores.npz'
    np.savez_compressed(dest,**scores)
    (ROOT/'audit.json').write_text(json.dumps(dict(stats=stats,panel=gate['panel'],
        scores=c.digest(dest),code=c.digest(Path(__file__))),indent=2,allow_nan=False))


if __name__=='__main__':
    main()

"""Frozen reference, common data, and reciprocal global-token interventions."""
from pathlib import Path
import json
import time
import sys

import torch
import numpy as np

from c8_global import ROOT,ARMS,prev,c,make,signature,forward
from c6_audit import measure


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    lock=c.inputs()
    hashes={}
    for j in (0,1):
        fn=lambda folder,k:json.loads((folder/f'{k}_{j}.json').read_text())
        ref=fn(prev.ROOT,'both_equal')['cfg']
        for arm in ARMS:
            cfg=fn(ROOT,arm)
            key=f'{arm}_{j}'
            assert cfg['sha']==c.digest(ROOT/(key+'.pt'))
            assert cfg['cfg']['code']==signature(j) and len(cfg['rows'])==6
            assert all(cfg['cfg'][k]==ref[k] for k in ('order','init'))
            hashes[key]=cfg['sha']
    panel=Path("held/draws.npz")
    old=json.loads((prev.ROOT/'audit.json').read_text())
    assert c.digest(panel)==old['panel'] and c.digest(prev.ROOT/'scores.npz')==old['scores']
    truth=np.load(prev.ROOT/'scores.npz')
    data=np.load(panel)
    h=data['h'][data['ids']]
    bank=torch.from_numpy(h).cuda()
    x=torch.from_numpy(data['p']).cuda()
    scores={}
    audit={}
    for seed in range(2):
        for arm in ARMS:
            key=f'{arm}_{seed}'
            net=make(seed,arm,'cuda',lock)
            weights=torch.load(ROOT/(key+'.pt'),map_location='cpu',weights_only=True)['net']
            for k,w in net.state_dict().items():
                if not k.startswith('message.'):
                    assert torch.equal(w.cpu(),weights[k])
            net.load_state_dict(weights)
            net.eval()
            for variant in ('normal','switch','mute'):
                if variant=='switch':
                    net.message.mode='constant' if arm=='global_equal' else 'global'
                name=key if variant=='normal' else key+'_'+variant
                torch.cuda.synchronize()
                start=time.perf_counter()
                chunks=[forward(net,g,p,True,variant,True) for g,p in zip(bank.split(96),x.split(96))]
                y,stats=[torch.cat(t).cpu().numpy() for t in zip(*chunks)]
                elapsed=time.perf_counter()-start
                assert np.array_equal(y[:,0],data['p'])
                assert stats[:,:,[0,4]].max()<1e-9
                q=measure(h,y)
                if variant=='mute':
                    np.testing.assert_allclose(q,truth[f'frozen_{seed}'],rtol=0,atol=1e-8)
                    continue
                scores[name]=q
                path=ROOT/(name+'.npy')
                np.save(path,y)
                a=stats[data["stage"]==0]
                audit[name]=dict(sha=c.digest(path),gap=float(stats[:,:,0].max()),
                    move=float(a[:,:,1].mean()),total=float(a[:,:,2].sum(1).mean()),seconds=elapsed)
                print(name,elapsed,flush=True)
    dest=ROOT/'scores.npz'
    np.savez_compressed(dest,**scores)
    files=['c8_mask.py','c8_global.py','c8_audit.py','mask0.npz','mask1.npz','fixed0.json','fixed1.json']
    meta=dict(audit=audit,weights=hashes,old=old['scores'],panel=old['panel'],scores=c.digest(dest),
              files={k:c.digest(ROOT/k) for k in files})
    (ROOT/'audit.json').write_text(json.dumps(meta,indent=2))


if __name__=='__main__':
    main()

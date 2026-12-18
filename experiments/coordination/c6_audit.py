"""All checkpoints must be sealed before the common C6 development replay."""
from pathlib import Path
import json
import sys
import time
import numpy as np
import torch

from c6_attention import ROOT, MODES, EPOCHS, inputs, digest, build, forward


def measure(h, x):
    assert np.isfinite(x).all() and x.min()>=-1e-10 and x.max()<=1+1e-10
    d=-np.diff(x,axis=1)
    assert d.min()>=-1e-10 and d.sum(2).max()<10+1e-9
    g=h.copy()
    i=np.arange(100)
    g[:,i,i]=0
    rates=np.log2(1+h[:,i,i][:,None]*x/(1+x@g.transpose(0,2,1)))
    gap=(1.5-rates[:,:,:50]).clip(0)
    assert np.diff(gap,axis=1).max()<=1e-8
    return np.stack((rates.mean(2),gap.mean(2),gap.max(2)),2)


@torch.no_grad()
def evaluate(old):
    torch.set_num_threads(1)
    lock=inputs()
    bundle=json.loads((ROOT/'gate.json').read_text())
    assert bundle['code']==digest(ROOT/'c6_attention.py')
    ref=json.loads((old/'gate.json').read_text())
    assert ref['panel']==digest(Path('held/draws.npz'))
    jobs={}
    for seed in range(2):
        signatures=set()
        initial=set()
        for arm in MODES:
            dst=ROOT/f"{arm}_{seed}.pt"
            record=json.loads(dst.with_suffix('.json').read_text())
            assert record['sha']==digest(dst) and record['config']['code']==bundle['code']
            assert len(record['rows'])==EPOCHS and all(r['n']==21 for r in record['rows'])
            signatures.add(record['config']['order'])
            if arm!='base':
                initial.add(record['config']['init'])
            jobs[arm,seed]=dst
        assert len(signatures)==len(initial)==1
    panel=np.load('held/draws.npz')
    h=panel['h'][panel['ids']]
    data=torch.from_numpy(h).cuda()
    x=torch.from_numpy(panel['p']).cuda()
    scores,meta={},{}
    for seed in range(2):
        f=old/f'B_net_{seed}_1.npy'
        assert digest(f)==ref['models'][f.stem]
        scores[f'frozen_{seed}']=measure(h,np.load(f))
    for (arm,seed),dst in jobs.items():
        net=build(seed,arm,'cuda',lock)
        net.load_state_dict(torch.load(dst,map_location='cpu',weights_only=True)['net'])
        net.eval()
        variants=['normal']
        if arm!='base':
            variants+=['shift','mute']
        if arm=='both':
            variants+=['sets','ask','listen']
        for mode in variants:
            label=dst.stem+('' if mode=='normal' else '_'+mode)
            if arm!='base':
                net.message.mode=mode if mode in MODES else arm
            acts=[]
            def hook(module,inp,output):
                acts.append(output.abs().mean())
                if mode=='mute':
                    return torch.zeros_like(output)
            if arm!='base':
                handle=net.message.register_forward_hook(hook)
            torch.cuda.synchronize()
            start=time.perf_counter()
            p=torch.cat([forward(net,a,b,trace=True,shift=mode=='shift')
                         for a,b in zip(data.split(96),x.split(96))]).cpu().numpy()
            elapsed=time.perf_counter()-start
            if arm!='base':
                handle.remove()
            assert np.array_equal(p[:,0],panel['p'])
            scores[label]=measure(h,p)
            path=ROOT/(label+'.npy')
            np.save(path,p)
            meta[label]=dict(seconds=elapsed,abs_logit=float(torch.stack(acts).mean()) if acts else 0.,
                             sha=digest(path))
            print(label,elapsed,flush=True)
    dest=ROOT/'scores.npz'
    np.savez_compressed(dest,**scores)
    (ROOT/'audit.json').write_text(json.dumps(dict(variants=meta,panel=ref['panel'],scores=digest(dest),
        code=digest(Path(__file__))),indent=2,allow_nan=False))


if __name__=='__main__':
    evaluate(Path(sys.argv[1]))

"""Verify the fixed candidate, compile a reusable weight manifest and paired summaries."""
from pathlib import Path
from hashlib import sha256
import json

import numpy as np
import torch
from src.genfp.aligned import AlignedPolicy
from .u1_report import ROOT,transport,lp,radio

PATHS={'air':'','power':'aligned','function':'aligned','packing':'aligned',
       'covering':'aligned','micro':'qualified'}


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def weights(label,seed):
    folder=ROOT/PATHS[label]
    name=f'{label}_{seed}'
    f=folder/(name+'.pt')
    if label=='air':
        key=json.loads((ROOT/'air.json').read_text())[str(seed)]
    else:
        key=json.loads(f.with_suffix('.json').read_text())
    assert digest(f)==key['sha']
    state=torch.load(f,map_location='cpu',weights_only=True)
    if label!='air':
        assert len(state.get('hist',state.get('log',[])))==(8 if label in ('packing','covering') else 16)
        state=state['weights']
    model=AlignedPolicy().double()
    model.load_state_dict(state,strict=True)
    assert sum(p.numel() for p in model.parameters())==5115
    return model.eval(),dict(path=f.relative_to(ROOT).as_posix(),sha256=key['sha'])


def independent():
    panels=[np.load(ROOT/'qualified'/f'fresh_{n}.npz') for n in (24,42,150,300)]
    assert len(set(np.concatenate([a['ids'] for a in panels])))==96
    result={}
    for kind in ('D','N','event'):
        def get(model):
            x=np.concatenate([p[f'{kind}_{model}'] for p in panels])
            assert x.shape==(96,16,3) and np.isfinite(x).all()
            ok=x[:,:,1]>=0
            if kind=='event':
                assert not ok[:,0].any()
            else:
                assert ok[:,0].all()
            best=np.where(ok,x[:,:,0],np.inf).min(1)
            win=x[:,:,2]>0
            return best,x[:,0,0],dict(success=int(win.any(1).sum()),end=int(win[:,-1].sum()),
                                     t_first=float(np.median(win.argmax(1)[win.any(1)])))
        ref,start,baseline=get('MD')
        result[kind]={'MD':baseline}
        for s in (0,1):
            best,initial,item=get(s)
            np.testing.assert_array_equal(initial,start)
            common=np.isfinite(best)&np.isfinite(ref)
            delta=best[common]/ref[common]-1
            item.update(common=int(common.sum()),relative=float(delta.mean()),wins=int((delta<0).sum()))
            result[kind][s]=item
    return result


def masks():
    data=np.load(ROOT/'qualified/masks.npz')
    out={}
    for k in ('full','no_cost','no_current','neither'):
        def collect(i):
            return np.concatenate([data[f'{flag}_{i}_{seed}_{k}'] for flag in (0,1) for seed in (0,1)])
        regular,injury=collect(0),collect(1)
        ok=regular[:,:,1]>=0
        best=np.where(ok,regular[:,:,0],np.inf).min(1)
        out[k]={'success':int((regular[:,:,2]>0).any(1).sum()),'n':len(regular),
                'saving':float((1-best/regular[:,0,0]).mean()),
                'recovered':int((injury[:,:,1]>=0).any(1).sum()),'events':len(injury)}
    return out


def rays():
    results={}
    for k,v in json.loads((ROOT/'aligned/fresh.json').read_text()).items():
        if k.startswith('ids'):
            continue
        ref=np.asarray(v['ref'])
        assert ref[:,1:3].max()<=1e-7
        fixed=np.min(v['fixed_0'],1)
        summary=dict(price=float(ref[:,3].mean()),fixed=float(fixed.mean()))
        for s in (0,1):
            val=np.asarray(v[f'full_{s}'])
            assert val.shape==(100,16) and val.min()>-1.e-7
            gap=val.min(1)
            summary[s]=dict(mean=float(gap.mean()),last=float(val[:,-1].mean()),
                            priceWins=int((gap<ref[:,3]).sum()),fixedWins=int((gap<fixed).sum()))
        results[k]=summary
    return results


if __name__=='__main__':
    paths={f'{k}_{s}':weights(k,s)[1] for k in PATHS for s in (0,1)}
    code={str(p):digest(p) for p in (Path('src/genfp')/f for f in
                                     ('coordination.py','aligned.py','resource_frames.py'))}
    result={'weights':paths,'code':code,'fresh_micro':independent(),'micro_val':masks(),
            'fresh_lp':rays(),'wireless':radio(),'lp':lp(ROOT/'aligned')}
    with np.load(ROOT/'aligned/ray_masks.npz') as check:
        result['lp_val']={k:float(np.min(v,1).mean()) for k,v in check.items()}
    result['development']={**transport(ROOT/'aligned',('power','function')),
                           **transport(ROOT/'qualified',('micro',))}
    (ROOT/'candidate.json').write_text(json.dumps(result,allow_nan=False,indent=2))
    print(result['fresh_micro'],result['micro_val'],result['lp_val'])

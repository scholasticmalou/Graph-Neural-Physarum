"""Distinguish recipient placement from concentration at fixed donors and correction TV."""
from multiprocessing import get_context
from collections import Counter

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from audit import (ROOT, OUT, STAMP, TOL, a, e, digest, setup, gather, state, response,
                   solve_direction, measure, write_result, track_gga_calls, SOURCE)

LOCK = e.read(ROOT/'finished.json')
assert LOCK['stamp']==STAMP
DEST = ROOT/'location'


def place(x,y,lo,hi,prior,dest,marg,J):
    """Both shuffles retain the exact same vector of withdrawals."""
    inc = prior.clip(min=0.)
    take = prior.clip(max=0.)
    oracle = dest.clip(min=0.)
    new = {}
    # Keep the witness's increment multiset; assign in strictly positive model order.
    order = np.argsort(-inc,kind='stable')
    sorted_gain = np.sort(oracle)[::-1]
    trial = y+take
    trial[order] += sorted_gain
    if not np.any((sorted_gain>1.e-12)&(inc[order]<=0)):
        new['model_order'] = trial
    # Keep the learned increment multiset. Reassign it to maximize lift at the
    # weakest protected scenario-user pair after the fixed linearized withdrawals.
    index = (marg+J@take).argmin()
    benefit = J[index,:,None]*inc[None,:]
    valid = (inc[None,:]<=hi[:,None]-y[:,None]+1e-12) & ((take[:,None]==0)|(inc[None,:]==0))
    row,col = linear_sum_assignment(np.where(valid,-benefit,np.inf))
    trial = y+take
    trial[row] += inc[col]
    new['rank_only'] = trial
    for name,w in new.items():
        pos = np.sort(inc if name=='rank_only' else oracle)
        assert abs(np.sort((w-y).clip(min=0.))-pos).max()<1.e-11
        assert abs((w-y).clip(max=0.)-take).max()<1.e-11
    return new


@torch.no_grad()
def shard(i):
    source = OUT/f'{i}.json'
    assert digest(source)==LOCK['files'][str(i)]
    raw = e.read(source)
    assert raw['data']==digest(source.with_suffix('.npz'))
    designs = np.load(source.with_suffix('.npz'))['w']
    g,base,q = gather(i)
    co,top = a.ADAPTER.coordinates(g),a.prepare_topology(g)
    y = q['base']
    candidates = {}
    slot = {}
    with track_gga_calls() as meter:
        sol,m,kw = state(g,co,y)
        dp,pk = response(g,co,top,y,sol)
        for j,case in enumerate(raw['cases']):
            assert base[j]['id']==case['id']
            candidates[j] = []
            original = next(z for z in case['results'] if z['arm']=='actual')
            witness = next(z for z in case['results'] if z['arm']=='receive')
            case['initial_ok'] = original['guard']
            case['recipient_ok'] = witness['guard']
            case['results'] = []
            if original['guard']:
                continue
            mask = top.edge_mask[j].numpy()
            x,Y,z = (q[k][j].numpy()[mask] for k in ('x','base','actual'))
            lo,hi = co.lower[j].numpy()[mask],co.upper[j].numpy()[mask]
            r = case['radius']
            p = np.array(case['protected'])
            n = len(x)
            margins = m[j].numpy()[:,p].reshape(-1)
            J = dp[j].numpy()[:,p,:][:,:,mask].reshape(-1,n)
            seed = case['seed']
            if seed not in slot:
                slot[seed] = np.load(SOURCE/'eval'/f'{i}_wide_sec{seed}.npz')['slots']
            signal = slot[seed][case['step']-1,case['offset'],mask,7:9]
            active = signal.max(1)>1.e-10
            ref = designs[witness['index'],mask]
            raw_move,ref_move = z-Y,ref-Y
            learn,oracle = [v.clip(min=0)/r for v in (raw_move,ref_move)]
            primary = int(oracle.argmax())
            case['profile'] = dict(pipe=primary,signal=bool(active[primary]),up=bool(signal[primary,0]>1.e-10),
                down=bool(signal[primary,1]>1.e-10),learnt_peak=float(learn.max()),ref_peak=float(oracle.max()),
                learnt_at_peak=float(learn[primary]),rank=int((learn>learn[primary]+1.e-10).sum()+1),
                overlap=float(np.minimum(learn,oracle).sum()),active_share=float(learn[active].sum()))
            trial = place(x,Y,lo,hi,raw_move,ref_move,margins,J)
            for name,allow in [('visible',active),('same_set',raw_move>0)]:
                w,_,_ = solve_direction(x,Y,z,lo,np.where(allow,hi,Y),margins,J,pk[j].numpy()[mask],r,'receive')
                if w is not None:
                    assert not ((w-Y)[~allow]>1e-11).any()
                    trial[name] = w
            for name,w in trial.items():
                if (w<lo-1e-11).any() or (w>hi+1e-11).any() or np.ptp(np.log(w/x))>6+1.e-9:
                    continue
                assert abs(np.minimum(w-Y,0.)-np.minimum(raw_move,0.)).max()<1.e-10
                padded = np.zeros_like(mask,dtype=float)
                padded[mask] = w
                candidates[j].append((name,1.,padded,None))
        if any(candidates.values()):
            arrays,counts = measure(g,top,raw['cases'],q,candidates)
        else:
            arrays,counts = {},{}
    path = DEST/f'{i}.npz'
    np.savez_compressed(path,**arrays)
    write_result(DEST/f'{i}.json',dict(script=digest(ROOT/'location.py'),source=digest(source),cases=raw['cases'],
                         counts=counts,data=digest(path),calls=meter.to_dict()))
    print(i,counts,flush=True)


if __name__=='__main__':
    setup()
    DEST.mkdir(exist_ok=True)
    with get_context('fork').Pool(8) as pool:
        pool.map(shard,[int(i) for i in LOCK['files']],chunksize=1)
    write_result(ROOT/'located.json',dict(code=digest(ROOT/'location.py'),
                 files={k:digest(DEST/f'{k}.json') for k in LOCK['files']}))
    print('LOCATION VERIFIED')

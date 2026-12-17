"""Receiver-only decomposition of the logit gap hidden below the proposed lower bound."""
from multiprocessing import get_context
import numpy as np
import torch
from audit import (ROOT, OUT, SOURCE, a, e, digest, setup, gather, state, response,
                   solve_direction, measure, write_result, track_gga_calls)
from location import DEST as BEFORE

LOCATED = e.read(ROOT/'located.json')
DEST = ROOT/'floor'


def waterline(x,y,score,lo,hi):
    interior = (y>lo+1e-11)&(y<hi-1e-11)
    assert interior.any()
    tau = np.median((score-np.log(y/x))[interior])
    assert np.max(abs(np.clip(x*np.exp(score-tau),lo,hi)-y))<2.e-10
    return tau


def reprice(y,hi,take,offset,r):
    # Donors are fixed. Redistribute only positive increments, at the exact same total.
    def gains(t):
        v = np.minimum(y*np.exp(offset-t),hi)-y
        return np.where(take<0,0.,v.clip(min=0.))
    low,high = -32.,32.
    assert gains(low).sum()>=r-1.e-12
    for _ in range(64):
        mid = (low+high)/2
        if gains(mid).sum()>r:
            low = mid
        else:
            high = mid
    return y+take+gains((low+high)*.5)


@torch.no_grad()
def shard(i):
    src = BEFORE/f'{i}.json'
    assert digest(src)==LOCATED['files'][str(i)]
    cases = e.read(src)['cases']
    g,orig,q = gather(i)
    co,top = a.ADAPTER.coordinates(g),a.prepare_topology(g)
    plans = {j:[] for j in range(len(cases))}
    with track_gga_calls() as meter:
        sol,h,p = state(g,co,q['base'])
        dp,dk = response(g,co,top,q['base'],sol)
        for j,row in enumerate(cases):
            row['results'] = []
            if row['initial_ok']:
                continue
            assert row['id']==orig[j]['id']
            mask = top.edge_mask[j].numpy()
            x,y,z,s,t = [q[k][j].numpy()[mask] for k in ('x','base','actual','score','action')]
            lo,hi = co.lower[j].numpy()[mask],co.upper[j].numpy()[mask]
            a0,a1 = waterline(x,y,s,lo,hi),waterline(x,z,t,lo,hi)
            delta = t-s
            eff = delta-(a1-a0)
            slack = np.log(y/x)-s+a0
            floor = y<=lo+1e-11
            take = (z-y).clip(max=0.)
            r = row['radius']
            off = delta-slack
            shadow = reprice(y,hi,take,off,r)
            assert max(abs(shadow-z))<2.e-10
            reset = reprice(y,hi,take,off+np.where(floor,slack,0.),r)
            assert np.max(abs((reset-y).clip(max=0)-take))<2.e-10
            P = row['protected']
            J = dp[j].numpy()[:,P][:,:,mask].reshape(-1,len(x))
            no_floor,_,_ = solve_direction(x,y,z,lo,np.where(floor,y,hi),h[j].numpy()[:,P].reshape(-1),
                                          J,dk[j].numpy()[mask],r,'receive')
            k = row['profile']['pipe']
            eligible = (take>=-1.e-12)&(y<hi-1.e-11)
            row['floor'] = dict(pinned=bool(floor[k]),slack=float(slack[k]),relative=float(eff[k]),
                reset_share=float((reset[k]-y[k])/r),rank=int((eligible&(delta>delta[k]+1e-10)).sum()+1),
                pinned_pipes=int(floor.sum()),edges=int(len(x)),live=int(eligible.sum()),
                reset_tv=float(abs(reset-z).sum()*.5),original_tv=float(abs(shadow-z).sum()*.5))
            for label,value in [('reset',reset),('exclude_floor',no_floor)]:
                if value is None or np.ptp(np.log(value/x))>6.+1.e-9:
                    continue
                w = np.zeros(mask.shape)
                w[mask] = value
                plans[j].append((label,1.,w,None))
        data,counts = measure(g,top,cases,q,plans) if any(plans.values()) else ({},{})
    path = DEST/f'{i}.npz'
    np.savez_compressed(path,**data)
    write_result(DEST/f'{i}.json',dict(source=digest(src),cases=cases,counts=counts,data=digest(path),
                                   calls=meter.to_dict()))
    print(i,counts,flush=True)


if __name__=='__main__':
    setup()
    DEST.mkdir(exist_ok=True)
    with get_context('fork').Pool(8) as pool:
        pool.map(shard,[int(i) for i in LOCATED['files']],chunksize=1)
    write_result(ROOT/'priced.json',dict(code=digest(ROOT/'floor.py'),
                 files={k:digest(DEST/f'{k}.json') for k in LOCATED['files']}))
    print('PRICING VERIFIED')

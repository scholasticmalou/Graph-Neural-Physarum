"""Apply one independently chosen remote witness to the actor's actual next design."""
from multiprocessing import get_context
from pathlib import Path
from dataclasses import replace
import sys

import torch

from audit_frozen_locations import SHARDS, TOL, snapshots
from audit_frozen_paths import State, e, setup, step, write_result
from src.hanoi_hydraulics import track_gga_calls


@torch.no_grad()
def replay(job):
    i,s=job
    dest=Path('control')/f'witness_{i}_{s}.json'
    if dest.exists(): return
    src=Path(f'physics/{i}_{s}.json')
    assert e.digest(src)==e.read(Path('control/physics_seal.json'))[src.name]
    raw=e.read(src)['data']
    rows=[]
    with track_gga_calls() as count:
        for j,(meta,state) in enumerate(snapshots(i,s)):
            if 'cut' not in meta['tags']: continue
            phys=raw[j]
            assert all(meta[k]==phys[k] for k in meta)
            pool=[z for z in phys['pairs'] if z['flags'][2]]
            if not pool: continue
            def slack(z):
                A,B,C,D=z['service']
                return min(A+TOL,-TOL-B,-TOL-C,D+TOL)
            item=max(pool,key=slack)
            g,x,h,m=state
            p,q=phys['p'],item['q']
            b=g.effective_h_min().clone()
            b[:,[p,q]]=b.new_tensor(item['bb'])
            rec=dict(**meta,p=p,q=q,recv=item['recv'],give=item['give'],witness_mass=item['size'])
            for name,live,sign in [('original',g,1),('swapped',replace(g,h_min_node=b),-1)]:
                st=State(live)
                ob,_=st.observe(x)
                bound=m.bind_graph(live,st.top)
                y,next_h=step(bound,st,ob,h,x)
                recv,give=item['recv'],item['give']
                if sign<0: recv,give=give,recv
                # Preserve both bounds and the material sum at the actual post-action state.
                mass=min(item['size'],float(st.co.upper[0,recv]-y[0,recv]),float(y[0,give]-st.co.lower[0,give]))
                reverse=min(item['size'],float(st.co.upper[0,give]-y[0,give]),float(y[0,recv]-st.co.lower[0,recv]))
                amount=max(0.,min(mass,reverse))
                z=y.repeat(3,1)
                z[1,recv]+=amount
                z[1,give]-=amount
                z[2,recv]-=amount
                z[2,give]+=amount
                triple=State(live.slice([0,0,0]))
                def room(z):
                    return triple.stats(triple.solve(z))['room'].tolist()
                immediate=room(z)
                bound=m.bind_graph(triple.g,triple.top)
                hh=next_h.repeat(3,1,1)
                for k in range(meta['time']+1,15):
                    obs,_=triple.observe(z)
                    z,hh=step(bound,triple,obs,hh,z)
                terminal=room(z)
                if name=='original':
                    assert (terminal[0]>=-TOL)==meta['ok']
                rec[name]=dict(amount=amount,immediate=immediate,terminal=terminal)
            rows.append(rec)
    write_result(dest,dict(data=rows,calls=count.to_dict()))


if __name__=='__main__':
    setup()
    with get_context('fork').Pool(12) as pool:
        pool.map(replay,SHARDS,chunksize=1)

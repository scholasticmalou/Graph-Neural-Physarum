"""Freeze common histories and opposite-transfer tests using only the archived E24."""
import json
from multiprocessing import get_context
from pathlib import Path

import torch

from audit_frozen_locations import cuts, hydraulic_pairs
from audit_frozen_paths import State, a, e, policies, setup, step, write_result
from src.hanoi_hydraulics import track_gga_calls

HOLD = Path('holdout')
JOBS = [(i,s) for i in range(10) for s in range(2)]


@torch.no_grad()
def freeze(job):
    i,s = job
    dest = Path(f'physics/{i}_{s}.json')
    if dest.exists():
        return
    split,h,j = e.JOBS[i]
    keys = e.read(HOLD/'seal.json')[split]['keys'][j:j+8]
    m = policies(s)[1]
    old,g,x0,x,_ = e.inputs(split,h,j,True,folder=HOLD)['wide']
    st = State(g)
    bound = m.bind_graph(g, st.top)
    with track_gga_calls() as calls:
        hidden = a.prefix(m,old,x0,x,st.co,st.top)
        path,depth = [x],[]
        for t in range(16):
            obs,sol = st.observe(x)
            depth.append((-st.stats(sol)['room']).relu())
            if t < 15:
                x,hidden = step(bound,st,obs,hidden,x)
                path.append(x)
        depths = torch.stack(depth,1).tolist()
        history = torch.stack(path,1)
        rows = []
        for k,d in enumerate(depths):
            first = next((t for t in range(1,16) if d[t]<=e.TOL),None)
            time = cuts(dict(path=d,first_service=first))
            row = hydraulic_pairs(g.slice([k]),history[k:k+1,time],None,None)
            row.update(index=k,key=keys[k],seed=s,head=h,split=split,time=time,path=d,
                       relost=first is not None and d[-1]>e.TOL,first=first)
            rows.append(row)
    src = dest.with_suffix('.pt')
    torch.save(history,src)
    write_result(dest,dict(rows=rows,history=e.digest(src),calls=calls.to_dict()))
    print(dest, sum(w['flags'][2] for row in rows for w in row['pairs']), flush=True)


if __name__ == '__main__':
    setup()
    assert e.digest(HOLD/'seal.json')=='4ec7d87a781542ba8cece5513c4fb18fb7a0cfb20497d890fa42fa5393286e51'
    with get_context('fork').Pool(10) as pool:
        pool.map(freeze,JOBS,chunksize=1)
    files = [Path(f'physics/{i}_{s}.json') for i,s in JOBS]
    rows = [row for f in files for row in e.read(f)['rows']]
    assert len(rows)==160 and len(set(r['key'] for r in rows))==40
    counts = [sum(w['flags'][2] for w in r['pairs']) for r in rows]
    print('witness coverage, pairs, unique graphs',sum(v>0 for v in counts),sum(counts),
          len({r['key'] for r,v in zip(rows,counts) if v}))
    with Path('physics/seal.json').open('x') as f:
        json.dump({str(p):e.digest(p) for p in files+[HOLD/'seal.json']},f)

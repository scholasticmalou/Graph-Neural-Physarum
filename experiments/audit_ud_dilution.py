"""At fixed T1 states, perturb old UD scores toward W1; never feed the result back."""
import json
from multiprocessing import get_context
from pathlib import Path

import torch

from audit_ud_cross import (ROOT, JOBS, State, models, digest, inputs, a, e, setup,
                            physical, matched, track_gga_calls)


def perturb(batch, group, seed, cuts):
    old, g, x0, x, _ = batch
    st = State(g)
    obs = st.observe(x)[0]
    old_ud = models(seed)['O']
    base = models(seed)['N'].base
    pol, hist = [], []
    for key,m in [('O',old_ud), ('B',base)]:
        prev = a.prefix(m, old, x0, x, st.co, st.top)
        pol.append(m.bind_graph(g,st.top))
        v,h = pol[-1](obs,st.top,prev,st.co,x,x)
        assert torch.allclose(v,x.new_tensor([r['vectors'][key] for r in group]),rtol=0,atol=1e-12)
        hist.append(h)
    results=[]
    for prefix in ('NO','OO'):
        sample = [cuts[(r['key'],r['task'],seed,prefix)] for r in group]
        action = x.new_tensor([r['vectors'][prefix[0]] for r in group])
        factor = x.new_tensor([r['cells'][prefix].get('scale',1.) for r in group])
        y = a.propose(x,action*factor[:,None],st.co)
        obs1,sol = st.observe(y)
        assert (physical(st,sol)[0].amax(1)<=e.TOL).tolist()==[r['first'] for r in sample]
        O,B = [f(obs1,st.top,h,st.co,y,x)[0] for f,h in zip(pol,hist,strict=True)]
        target = a.tv(y,a.propose(y,O,st.co))
        # Reuse the actual gate value; there is no search over gate or score weights.
        level = y.new_tensor([r['l'] for r in sample])[:,None]
        mix = O + (1-level)*(B-O)
        natural = a.propose(y,mix,st.co)
        equal,info = matched(y,mix,st.co,target)
        for label,logits in [('O',O),('B',B)]:
            raw = a.propose(y,logits,st.co)
            d = physical(st, st.solve(raw))[0].amax(1)
            for j,r in enumerate(sample):
                assert abs(float(a.tv(y,raw)[j])-r['arms'][label]['tv'])<1e-10
                assert abs(float(d[j])-r['arms'][label]['gap'])<1e-8
        for name,p in [('blend',natural),('blend_eq',equal)]:
            gap = physical(st, st.solve(p))[0].amax(1)
            for j,r in enumerate(sample):
                r['arms'][name]=dict(gap=float(gap[j]),ok=bool(gap[j]<=e.TOL),tv=float(a.tv(y,p)[j]))
                if name=='blend_eq':
                    r['arms'][name].update({k:float(v[j]) for k,v in info.items()})
        results.extend(sample)
    return results


@torch.no_grad()
def run(i):
    cut = e.read(ROOT/f'cut_{i}.json')
    assert cut['code']==digest(ROOT/'audit_ud_second_cut.py')
    cuts={(r['key'],r['task'],r['seed'],r['cut']):r for r in cut['rows']}
    first=e.read(ROOT/f'cross_{i}.json')
    assert first['code']==digest(ROOT/'audit_ud_cross.py')
    rows=[]
    with track_gga_calls() as calls:
        batches=inputs(i)
        for task in ('tight','wide'):
            for seed in (0,1):
                group=[r for r in first['rows'] if r['task']==task and r['seed']==seed]
                rows.extend(perturb(batches[task],group,seed,cuts))
    assert len(rows)==len(cuts)==64
    out = dict(code=digest(Path(__file__)),calls=calls.to_dict(),rows=rows)
    (ROOT/f'stress_{i}.json').write_text(json.dumps(out,allow_nan=False))
    print(i,flush=True)


if __name__=='__main__':
    setup()
    with get_context('fork').Pool(12) as pool:
        pool.map(run,JOBS,chunksize=1)

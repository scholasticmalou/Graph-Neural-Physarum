"""Post-hoc T2 explanation of the T1-only intervention, with frozen parameters."""
from multiprocessing import get_context
import json
import sys

import torch

from audit_ud_cross import (ROOT, State, JOBS, a, e, digest, setup, inputs, matched,
                            models, physical, track_gga_calls)
from src.genfp_conditional import correction
from summarize_ud_cross import NAME

J = e.read(ROOT/(NAME+'.json'))


def span(v,mask):
    return v.masked_fill(~mask,-torch.inf).amax(1)-v.masked_fill(~mask,torch.inf).amin(1)


def replay(batch, group, seed):
    old, g, x0, x, _ = batch
    st = State(g)
    obs = st.observe(x)[0]
    act, after, pol = {}, {}, {}
    for k in ('O','N'):
        m = models(seed)[k]
        pol[k] = m.bind_graph(g, st.top)
        h = a.prefix(m, old, x0, x, st.co, st.top)
        act[k], after[k] = pol[k](obs, st.top, h, st.co, x, x)
        expected = x.new_tensor([r['vectors'][k] for r in group])
        torch.testing.assert_close(act[k], expected, rtol=0, atol=1e-12)
    oo = a.propose(x,act['O'],st.co)
    no = matched(x,act['N'],st.co,a.tv(x,oo))[0]
    result = []
    for prefix,y in [('OO',oo),('NO',no)]:
        # T0 hidden updates precede BoxSoftmax, so their values are identical at both cuts.
        current, sol = st.observe(y)
        depth = physical(st,sol)[0].amax(1)
        def read(k,h):
            return pol[k](current,st.top,h,st.co,y,x)[0]
        logs = []
        m = models(seed)['N']
        m.sink = logs.append
        try:
            new = read('N',after['N'])
        finally:
            m.sink = None
        r, = logs
        B,l = r['base'],r['l']
        assert (after['N'][:,0,-1]==1).all() and (l>0).all()
        prev = after['N'].clone()
        prev[...,32:-1]=0
        clear_h = read('N',prev)
        prev[...,32:]=0
        clear_both = read('N',prev)
        old_act = read('O',after['O'])
        full = B + correction(r['raw'],B)
        torch.testing.assert_close(new, (1-l[:,None])*B+l[:,None]*full,atol=1e-12,rtol=0)
        margin = 6*l-span(old_act-(1-l[:,None])*B,st.co.edge_mask)
        bias = (B-(B*y).sum(1,keepdim=True))
        table = {}
        for k,v in dict(O=old_act,N=new,B=B,open=full,clear_h=clear_h,reset=clear_both).items():
            point = a.propose(y,v,st.co)
            d=physical(st,st.solve(point))[0].amax(1)
            table[k]=dict(gap=d,ok=d<=e.TOL,tv=a.tv(y,point),
                          beta=(v*y*bias).sum(1)/(bias.square()*y).sum(1))
        amount=table['O']['tv']
        for k,v in dict(N_eq=new,B_eq=B).items():
            point, info = matched(y,v,st.co,amount)
            d=physical(st,st.solve(point))[0].amax(1)
            table[k]=dict(gap=d,ok=d<=e.TOL,tv=a.tv(y,point),**info)
        for i,src in enumerate(group):
            ref=src['cells'][prefix]
            assert abs(float(depth[i])-ref['gap'])<1e-8
            own=table[prefix[0]]
            assert abs(float(own['gap'][i])-ref['path'][1])<1e-8
            assert abs(float(own['tv'][i])-ref['next_tv'])<1e-10
            meta={k:src[k] for k in ('tag','task','head','seed','size','key')}
            meta.update(cut=prefix,first=ref['first'],both=all(src['cells'][p]['first'] for p in ('OO','NO')),
                        slack=float(margin[i]), **{k:float(r[k][i]) for k in ('m','alpha','rho','l')})
            meta['arms']={k:{field:v[i].item() for field,v in vals.items()} for k,vals in table.items()}
            result.append(meta)
    return result


@torch.no_grad()
def run(i):
    src=ROOT/f'cross_{i}.json'
    assert digest(src)==J['files'][str(i)]
    original=e.read(src)['rows']
    rows=[]
    with track_gga_calls() as calls:
        batches=inputs(i)
        for k in ('tight','wide'):
            for seed in (0,1):
                group=[r for r in original if r['task']==k and r['seed']==seed]
                rows.extend(replay(batches[k],group,seed))
    assert len(rows)==64
    dest=ROOT/f'cut_{i}.json'
    if sys.argv[1]=='all':
        dest.write_text(json.dumps(dict(rows=rows,calls=calls.to_dict(),code=digest(__file_path)),allow_nan=False))
    print(i, len(rows),sum(r['first'] and not r['arms']['N']['ok'] for r in rows),flush=True)


if __name__=='__main__':
    from pathlib import Path
    __file_path=Path(__file__)
    setup()
    if sys.argv[1]=='all':
        with get_context('fork').Pool(12) as pool:
            pool.map(run,JOBS,chunksize=1)
    else:
        run(89)

"""Frozen first-step UD crossover. Run with the archived conditional run as cwd."""
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import json
import sys
import time

import torch

from evaluate_conditional import State, a, e, u, digest, setup, inputs, historical, load
from audit_frozen_paths import STAMP
from src.hanoi_hydraulics import track_gga_calls

ROOT = Path(__file__).resolve().parent
SOURCE = Path('GENFP_CONDITIONAL_SERVICE_2026-12-13.json')
assert digest(SOURCE) == 'a9230a85fea38116811a767db39127b961653e31782c18a914581574138c59ac'
INDEX = e.read(SOURCE)
assert digest(Path('locked.json')) == INDEX['lock']
JOBS = [i for i in range(100) if i % 20 < 10]


@lru_cache(None)
def models(seed):
    m = u.c.base('margin', seed)
    assert a.sha256_tensors(m.state_dict()) == STAMP['weights']['margin'+str(seed)]
    return dict(O=historical('both', seed), N=load('both', seed), M=m.requires_grad_(False).eval())


def matched(x, logits, co, target):
    """Bracket the target in realized TV, not in logit norm."""
    low = torch.zeros_like(target)
    high = torch.ones_like(target)
    def step(scale):
        return a.propose(x, logits * scale[:, None], co)
    for _ in range(12):
        more = a.tv(x, step(high)) < target
        if not more.any():
            break
        high = torch.where(more, high * 2, high)
    else:
        raise ValueError(('unreachable', more, target, high))
    for _ in range(37):
        mid = (low + high) / 2
        more = a.tv(x, step(mid)) < target
        low = torch.where(more, mid, low)
        high = torch.where(more, high, mid)
    scale = (low+high)/2
    y = step(scale)
    error = (a.tv(x, y)-target).abs()
    assert error.max() <= 1.e-8
    gap = (logits.masked_fill(~co.edge_mask, -torch.inf).amax(1)
           - logits.masked_fill(~co.edge_mask, torch.inf).amin(1)) * scale
    return y, dict(scale=scale, error=error, spread=gap)


def physical(st, sol):
    g = st.g
    d = (g.effective_h_min()-sol['H'].amin(1)).relu().masked_fill(~st.top.free, 0.)
    power = sol['mean_diss_kw']
    assert d.isfinite().all() and power.isfinite().all()
    return d, power


def score(st, x, start, y, follow=None):
    """Keep the policy's post-decision memory fixed for the first intervention."""
    point = y
    levels, powers, amounts = [], [], []
    if follow is not None:
        bound, h = follow
        for _ in range(14):
            obs, sol = st.observe(point)
            d, p = physical(st, sol)
            levels.append(d)
            powers.append(p)
            act, h = bound(obs, st.top, h, st.co, point, x)
            new = a.propose(point, act, st.co)
            amounts.append(a.tv(point, new))
            point = new
    d, p = physical(st, st.solve(point))
    levels.append(d)
    powers.append(p)
    z = torch.stack(levels, 1)
    gap = z.amax(-1)
    ok = gap <= e.TOL
    risk = start > e.TOL
    born = (z > e.TOL) & ~risk[:,None,:]
    new1 = born[:,0].any(-1)
    out = dict(tv=a.tv(x, y), first=ok[:,0], new1=new1,
               cured=((z[:,0] <= e.TOL) | ~risk).all(-1),
               gap=gap[:,0], diss1=powers[0], n_new=born[:,0].sum(-1),
               original_gap=z[:,0].masked_fill(~risk, 0.).amax(1),
               new_gap=z[:,0].masked_fill(risk, 0.).amax(1))
    assert (out['first'] == (out['cured'] & ~new1)).all()
    if follow is not None:
        out.update(ok=ok[:,-1], clean=ok[:,-1] & ~born.any((1,2)),
                   new=born.any((1,2)), area=gap.sum(1), path=gap, diss=p,
                   reopened=((ok.cumsum(1)>0) & ~ok).any(1),
                   next_tv=amounts[0], final_gap=gap[:,-1])
    return out


def audit_batch(batch, refs, seed):
    old, g, x0, x, critical = batch
    st = State(g)
    obs, sol = st.observe(x)
    start, _ = physical(st, sol)
    assert (start.amax(1) > e.TOL).all()
    logits, follow = {}, {}
    logs = []
    for name, model in models(seed).items():
        bound = model.bind_graph(g, st.top)
        h = a.prefix(model, old, x0, x, st.co, st.top)
        if name == 'N':
            assert not h[...,32:].any()
            model.sink = logs.append
        else:
            logits[name+'0'] = bound(obs, st.top, None, st.co, x, x)[0]
        try:
            act, h_next = bound(obs, st.top, h, st.co, x, x)
        finally:
            if name == 'N':
                model.sink = None
        logits[name] = act
        follow[name] = (bound, h_next)
    record, = logs
    assert (record['l'] == 1).all()
    logits['B'] = record['base']
    assert torch.equal(logits['N'], record['base']+record['delta'])
    native = {k: a.propose(x, v, st.co) for k, v in logits.items()}
    tv = {k: a.tv(x,y) for k,y in native.items()}
    common = torch.minimum(tv['O'], tv['N'])
    assert common.min() > 0
    cells, probes = {}, {}
    for key in ('O', 'N'):
        cells[key+key] = score(st, x, start, native[key], follow[key])
        other = 'N' if key == 'O' else 'O'
        y, info = matched(x, logits[key], st.co, tv[other])
        cells[key+other] = dict(**score(st, x, start, y, follow[key]), **info)
        ray = x + (native[key]-x)*(common/tv[key])[:,None]
        assert (a.tv(x, ray)-common).abs().max() < 1.e-10
        probes['ray'+key] = score(st, x, start, ray)

    # Rotate only the component parallel to the same-state W1, before rematching.
    B = logits['B'] - (logits['B']*x).sum(1, keepdim=True)
    norm = (B.square()*x).sum(1)
    assert norm.min() > 1.e-12
    beta = {k:(logits[k]*x*B).sum(1)/norm for k in ('O','N')}
    change = (beta['N']-beta['O'])[:,None]*B
    logits['NwithO'] = logits['N'] - change
    logits['OwithN'] = logits['O'] + change
    for k in ('B','O0','M','M0','NwithO','OwithN'):
        if k in native:
            probes[k] = score(st, x, start, native[k])
        y, info = matched(x, logits[k], st.co, tv['O'])
        probes[k+'_eq'] = dict(**score(st, x, start, y), **info)

    raw = record['raw']
    room = torch.where(raw > 0, 3-logits['B'], 3+logits['B'])
    valid = st.co.edge_mask
    gain = 1 - (raw/room.clamp_min(1e-15)).tanh().square()
    meta = dict(betaO=beta['O'], betaN=beta['N'],
                low_gain=((gain<.1)&valid).sum(1), edges=valid.sum(1),
                start=start.amax(1), onset=record['l'])
    # CPU doubles retain identical material histories for the two natural cells.
    rows = []
    for j, src in enumerate(refs):
        def item(tensors):
            return {k:v[j].tolist() for k,v in tensors.items()}
        row = {k:v for k,v in src.items() if k!='out'}
        row.update(**item(meta), cells={k:item(v) for k,v in cells.items()},
                   probes={k:item(v) for k,v in probes.items()})
        for label, test in [('both', 'OO'), ('cboth','NN'), ('margin','M'), ('w1','B')]:
            ref = src['out'][label]
            got = (row['cells'] if test in cells else row['probes'])[test]
            assert abs(got['tv']-ref['first_tv']) < 1e-10
            assert abs(got['gap']-ref['path'][1]) < 1e-8
            if test in cells:
                assert all(got[k]==ref[k] for k in ('first','new','clean','reopened','ok'))
                assert max(abs(p-q) for p,q in zip(got['path'],ref['path'][1:],strict=True)) < 1e-8
                assert abs(got['diss']/ref['diss']-1) < 1e-8
        row['vectors'] = dict(x=x[j].tolist(), B=logits['B'][j].tolist(),
                              O=logits['O'][j].tolist(), N=logits['N'][j].tolist(),
                              mask=valid[j].tolist())
        rows.append(row)
    return rows

@torch.no_grad()
def run(i, trial=False):
    dest = ROOT/f'cross_{i}.json'
    if dest.exists() and not trial:
        assert e.read(dest)['code']==digest(Path(__file__))
        return
    tic = time.monotonic()
    path = Path(f'scores/full{i}.json')
    assert digest(path)==INDEX['delivery']['files'][path.name]
    source = e.read(path)
    assert source['lock']==INDEX['lock']
    split, head, offset = e.JOBS[i%20]
    rows = []
    with track_gga_calls() as calls:
        cases = inputs(i)
        for task in ('tight','wide'):
            for s in (0,1):
                refs = [r for r in source['rows'] if r['task']==task and r['seed']==s]
                keys = e.read(Path(refs[0]['tag'])/'seal.json')[split]['keys'][offset:offset+8]
                assert [r['key'] for r in refs]==keys and all(r['head']==head for r in refs)
                rows.extend(audit_batch(cases[task], refs, s))
    assert len(rows)==32
    out = dict(i=i, lock=INDEX['lock'],code=digest(Path(__file__)),seconds=time.monotonic()-tic,
               calls=calls.to_dict(),rows=rows)
    if not trial:
        tmp=dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(out,allow_nan=False))
        tmp.replace(dest)
    print(i,round(out['seconds'],2),out['calls']['total_calls'],
          {k:sum(r['cells'][k]['first'] for r in rows) for k in rows[0]['cells']},flush=True)


if __name__=='__main__':
    setup()
    if sys.argv[1]=='smoke':
        run(0, True)
        run(89, True)
    elif sys.argv[1]=='all':
        with get_context('fork').Pool(12) as pool:
            pool.map(run,JOBS,chunksize=1)
    else:
        raise ValueError(sys.argv[1])

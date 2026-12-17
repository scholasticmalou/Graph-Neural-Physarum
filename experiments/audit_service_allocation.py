"""Frozen, one-decision comparisons; run through the archived shared-gate launcher."""
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import torch
from evaluate_service_gates import a, c, e, State, digest, setup, model, old_rows, write_result
from audit_service_pair import history_hidden, comparisons, two_sided
from src.hanoi_hydraulics import (_build_user_incidence, _compute_resistance_coeff,
                                  _headloss_and_deriv_q, HW_KAPPA, track_gga_calls)

ROOT = Path(__file__).resolve().parent
NAME = 'GENFP_SERVICE_ALLOCATION_2026-12-13'
CODE = digest(Path(__file__))
PLAN = digest(ROOT / (NAME + '.md'))
LOCK = digest(Path('locked.json'))
assert LOCK == '1a205f2218f5467b92427ccf8ba40ccadce6984b95c5eed7f049d0c873e29dae'
PAIRS = Path('direct/GENFP_DIRECT_SERVICE_2026-12-13_pairs.json')
assert digest(PAIRS) == 'b11bfa969a7c4bae844a8222ff076c185fdddaa76856e2e08f994cf061a2fd4b'
INDEX = e.read(PAIRS)
assert INDEX['lock'] == digest(Path('direct/locked.json'))
assert digest(Path('common/seal.json')) == '7950a562a028a20443c7c59d5473ba4908ace73239de3894973acca96f1a8e4f'
COMMON = e.read(Path('common/seal.json'))
JOBS = [i for i in range(90) if i % 20 < 10]
SOURCES = dict(shared=LOCK, direct=INDEX['lock'], old=c.INDEX['lock'], protocol=PLAN)
assert e.TOL == 1e-4


@lru_cache(None)
def policy(k, s):
    return model('shared', s) if k == 'S' else c.historical('both', s).requires_grad_(False).eval()


def records(i, s):
    file = f'{i}_{s}.json'
    p = Path('direct/swaps') / file
    assert digest(p) == INDEX['files'][file]
    data = e.read(p)
    assert data['lock'] == INDEX['lock']
    p = Path('common') / file
    info = e.read(p)
    assert digest(p) == COMMON[str(p)] and digest(p.with_suffix('.pt')) == info['history']
    return data['rows'], info['rows'], p.with_suffix('.pt')


def seal():
    groups, pairs = Counter(), Counter()
    cases = []
    for i in JOBS:
        _, src = old_rows(i, False)
        for v in src:
            if v['task'] != 'wide':
                continue
            first = [v['out'][k]['first'] for k in ('both', 'direct')]
            g = ('both' if first[0] else 'S') if first[1] else ('O' if first[0] else 'neither')
            groups[g] += 1
            cases.append([i, v['seed'], v['index'], v['key'], g])
        for s in (0, 1):
            rows, _, _ = records(i, s)
            for w in rows:
                pairs['all'] += 1
                pairs[panel(i, w)] += 1
    assert groups == dict(O=86, S=38, both=357, neither=319)
    assert pairs == dict(all=1742, inner=1433, fifth=287, other=22)
    assert len({tuple(row[:3]) for row in cases}) == len(cases)
    stamps = {k + str(s): a.sha256_tensors(policy(k, s).state_dict()) for k in 'OS' for s in (0, 1)}
    write_result(ROOT / 'cases.json', dict(inputs=SOURCES, cases=cases, groups=groups, pairs=pairs, weights=stamps))
    print('SEALED', groups, pairs, digest(ROOT / 'cases.json'), flush=True)


def panel(i, w):
    if i >= 80:
        return 'fifth'
    return 'inner' if w['outputs']['control']['inner'] else 'other'


def observe(m, graph, st, obs, h, x):
    logs = []
    if hasattr(m, 'sink'):
        m.sink = logs.append
    try:
        raw, _ = graph(obs, st.top, h, st.co, x, x)
    finally:
        if hasattr(m, 'sink'):
            m.sink = None
    return raw, logs[0] if logs else None


def at_tv(x, raw, chart, tv):
    lo, hi = torch.zeros_like(tv), torch.ones_like(tv)
    for _ in range(12):
        need = a.tv(x, a.propose(x, raw * hi[:, None], chart)) < tv
        if not need.any():
            break
        hi = torch.where(need, 2 * hi, hi)
    for _ in range(38):
        mid = (lo + hi) / 2
        need = a.tv(x, a.propose(x, raw * mid[:, None], chart)) < tv
        lo, hi = torch.where(need, mid, lo), torch.where(need, hi, mid)
    y = a.propose(x, raw * hi[:, None], chart)
    assert (a.tv(x, y) - tv).abs().max() < 1e-8
    return y, hi


def shorten(x, y, tv):
    original = a.tv(x, y)
    assert (tv <= original + 1e-12).all()
    z = x + (y - x) * (tv / original.clamp_min(1e-16))[:, None]
    assert (a.tv(x, z) - tv).abs().max() < 1e-10
    return z


def redirect(x, y, ref, sign):
    # Freeze the opposite side of the transaction; exclude collisions with it.
    own, aim = sign * (y - x), sign * (ref - x)
    deficit = (aim.relu() - own.relu()).relu()
    extra = (own.relu() - aim.relu()).relu()
    allowed = deficit.masked_fill(own < 0, 0.)
    fraction = allowed.sum(1) / extra.sum(1).clamp_min(1e-16)
    assert (fraction <= 1 + 1e-8).all()
    fraction = fraction.clamp_max(1)
    z = y + sign * (allowed - fraction[:, None] * extra)
    assert (a.tv(x, z) - a.tv(x, y)).abs().max() < 1e-10
    assert ((sign * (z-x)).clamp_max(0) - own.clamp_max(0)).abs().max() < 1e-10
    return z, fraction


def head(st, sol):
    return (sol['H'].amin(1) - st.g.effective_h_min()).masked_fill(~st.top.free, torch.inf)


def distance(st, users):
    # Distance from user to nearer endpoint; traverse undirected active edges.
    n = st.top.free.size(1)
    i, j = st.top.edge_index.unbind(1)
    d = torch.full_like(st.top.free, n, dtype=torch.long)
    d.scatter_(1, users[:, None], 0)
    for _ in range(n):
        val = torch.minimum(d.gather(1, i), d.gather(1, j)).masked_fill(~st.top.edge_mask, n)
        last = d.clone()
        for endpoint in (i, j):
            d.scatter_reduce_(1, endpoint, val + 1, reduce='amin')
        if torch.equal(last, d):
            return val
    raise RuntimeError('unresolved hop distances')


def secant(st, y, z, sy, sz, users, scenarios):
    """Two-endpoint head allocation for fixed target/scenario (offline, no gradients)."""
    g, mask, free = st.g, st.top.edge_mask, st.top.free
    row = torch.arange(len(y))
    def fields(u, sol):
        r = _compute_resistance_coeff(st.co.to_native(u), g.lengths, g.roughness, mask)
        q = sol['Q'][row, scenarios]
        f, d, _ = _headloss_and_deriv_q(q[:, None], torch.ones_like(r), mask)
        return r, q, f[:, 0], d[:, 0]
    r, q, f, j = fields(y, sy)
    R, Q, F, J = fields(z, sz)
    df = torch.where((Q-q).abs() > 1e-10 * torch.maximum(Q.abs(), q.abs()), (F-f)/(Q-q), .5*(j+J))
    C = (2 / ((R+r)*df)).masked_fill(~mask, 0.)
    B = _build_user_incidence(st.top.edge_index, free.size(1), free, mask, y.dtype)
    L = (B*C[:, None]) @ B.transpose(1, 2) + torch.diag_embed((~free).double())
    rhs = torch.zeros_like(free, dtype=y.dtype).scatter_(1, users[:, None], 1.)
    phi = torch.linalg.solve(L, rhs.unsqueeze(-1))
    coeff = (B.transpose(1, 2) @ phi).squeeze(-1)*C*(F+f)*.5
    slope = torch.where((z-y).abs() > 1e-10 * torch.maximum(y, z), (R-r)/(z-y),
                        -(HW_KAPPA/st.co.exponent)*(R+r)/(z+y)).masked_fill(~mask, 0.)
    credit = coeff*slope
    pieces = credit*(z-y)
    actual = (sz['H']-sy['H'])[row, scenarios, users]
    error = (pieces.sum(1)-actual).abs()
    assert torch.isfinite(credit).all() and error.max() < 1e-6, error
    return pieces, credit, error


def item(values, j):
    return {k:v[j].tolist() for k,v in values.items()}


def wealth(st, sol, x, y, original):
    gaps = (-head(st, sol)).relu()
    old = gaps.masked_fill(~original, 0.).amax(1)
    fresh = gaps.masked_fill(original, 0.).amax(1)
    gap = torch.maximum(old, fresh)
    return dict(gap=gap, ok=gap <= e.TOL, old=old, fresh=fresh, tv=a.tv(x,y),
                count=(gaps > e.TOL).sum(1), power=sol['mean_diss_kw'])


def allocation(st, x, y, z, sy, sz, original):
    row = torch.arange(len(x))
    room = head(st, sy).masked_fill(~original, torch.inf)
    p = room.argmin(1)
    scenario = sy['H'][row, :, p].argmin(1)
    pieces, cost, err = secant(st, y, z, sy, sz, p, scenario)
    dist = distance(st, p)
    inc = cost*((z-x).relu() - (y-x).relu())
    release = cost*((x-y).relu() - (x-z).relu())
    assert (inc+release-pieces).abs().max() < 1.e-7
    out = dict(p=p, scenario=scenario, before=room[row,p], after=head(st,sz)[row,p], error=err,
               total=pieces.sum(1), gain=inc.sum(1), release=release.sum(1),
               best=pieces.argmax(1), worst=pieces.argmin(1))
    for k, filt in [('near',dist<=1),('far',dist>=2),('one',dist==0),('two',dist==1)]:
        m=filt & st.top.edge_mask
        out[k]=(pieces*m).sum(1)
        out[k+'_gain']=(inc*m).sum(1)
        out[k+'_release']=(release*m).sum(1)
        out[k+'_add']=((y-x).relu()*m).sum(1)
        out[k+'_take']=((x-y).relu()*m).sum(1)
        out[k+'_help']=((cost>0)*(y-x).relu()*m).sum(1)
    return out, dict(credit=cost, hops=dist, effect=pieces)


def wide(i, s, batch, refs):
    old, g, x0, x, _ = batch
    st = State(g)
    obs, sol = st.observe(x)
    original = head(st,sol) < -e.TOL
    assert original.any(1).all()
    designs, raw, tv, info = {}, {}, {}, {}
    for k in 'OS':
        m = policy(k, s)
        h = a.prefix(m,old,x0,x,st.co,st.top)
        act, log = observe(m,m.bind_graph(g,st.top),st,obs,h,x)
        if k=='S':
            assert not h[...,32:].any() and (log['gate']==1).all()
            torch.testing.assert_close(act, (3*log['raw'].tanh()).masked_fill(~st.top.edge_mask,0.))
        raw[k]=act
        designs[k+k]=a.propose(x,act,st.co)
        tv[k]=a.tv(x,designs[k+k])
    small=torch.minimum(tv['O'],tv['S'])
    for k,l in ('OS','SO'):
        designs[k+l],info['scale'+k]=at_tv(x,raw[k],st.co,tv[l])
        designs[k]=shorten(x,designs[k+k],small)
    for k,l in ('OS','SO'):
        for label, sign in [('in',1),('out',-1)]:
            designs[k+label],info[k+label]=redirect(x,designs[k],designs[l],sign)
    solutions={k:st.solve(y) for k,y in designs.items()}
    values={k:wealth(st,solutions[k],x,y,original) for k,y in designs.items()}
    accounts, detail = {}, dict(x=x, ends=st.top.edge_index, mask=st.top.edge_mask)
    for k,l in ('OS','SO'):
        accounts[k],v=allocation(st,x,designs[k],designs[l],solutions[k],solutions[l],original)
        detail.update({k+'_'+key:w for key,w in v.items()})
        detail[k]=designs[k]
        detail[k+'_raw']=raw[k]
    rows=[]
    for j,r in enumerate(refs):
        assert r['index']==j and r['seed']==s
        cells={k:item(v,j) for k,v in values.items()}
        for k,name in [('S','direct'),('O','both')]:
            v,ref=cells[k+k],r['out'][name]
            assert v['ok']==ref['first'] and abs(v['tv']-ref['first_tv'])<1.e-10
            assert abs(v['gap']-ref['path'][1])<1.e-8 and (v['old']<=e.TOL)==ref['cured']
        rows.append(dict(i=i,seed=s,index=j,tag=r['tag'],key=r['key'],head=r['head'],size=r['size'],
                   cells=cells,info=item(info,j),account={k:item(v,j) for k,v in accounts.items()}))
    return rows,detail


def swap_weights(st, x, y, left, right, p, q, recv, give, decompose):
    # The only crossed field is the required head. Hydraulic solutions remain valid.
    sy, sz = st.solve(y), st.solve(x)
    hy, hz = sy['H'].amin(1), sz['H'].amin(1)
    def minroom(h,b):
        return (h-b).masked_fill(~st.top.free,torch.inf).amin(1)
    a0,b0,a1,b1=minroom(hy,left),minroom(hz,left),minroom(hz,right),minroom(hy,right)
    row=torch.arange(len(p))
    dp,dq=(hy-hz)[row,p],(hz-hy)[row,q]
    out=dict(dp=dp,dq=dq,user=torch.minimum(dp,dq)>1e-6,
             dm=a0-b0,dn=a1-b1,system=torch.minimum(a0-b0,a1-b1)>1e-6,
             joint=torch.minimum(a0,a1)>=-e.TOL,cross=torch.minimum(b0,b1)>=-e.TOL,
             room=a0,swap=a1,cross1=b0,cross2=b1)
    if not decompose:
        return out
    edges=torch.arange(y.size(1))[None,:]
    pair=(edges==recv[:,None])|(edges==give[:,None])
    dist=torch.minimum(distance(st,p),distance(st,q))
    assert (dist[pair]>=3).all()
    for prefix,tgt,worse,better,first,last in [('p',p,sz,sy,x,y),('q',q,sy,sz,y,x)]:
        # Fixed scenario chosen on the wrong assignment. Report scenario switches separately.
        sc=worse['H'][row,:,tgt].argmin(1)
        pieces,_,err=secant(st,first,last,worse,better,tgt,sc)
        out[prefix+'_change']=sc!=better['H'][row,:,tgt].argmin(1)
        out[prefix+'_pair']=(pieces*pair).sum(1)
        out[prefix+'_near']=(pieces*(dist<=2)).sum(1)
        out[prefix+'_other']=(pieces*((dist>=3)&~pair)).sum(1)
        out[prefix+'_error']=err
    return out


def swaps(i,s,batch,arm,source):
    old,g,x0,x,_=batch
    refs,info,path=source
    if not refs:
        return []
    history=torch.load(path,weights_only=True)
    assert torch.equal(x,history[:,0])
    m=policy(arm,s)
    hs=history_hidden(m,g,old,x0,history,info)
    out=[]
    for j,r in enumerate(info):
        entries=[z for z in refs if z['index']==j]
        if not entries:
            continue
        t=r['time']
        n=len(entries)
        graph=g.slice([j]*(n+1))
        b=graph.effective_h_min().clone()
        for k,w in enumerate(entries,1):
            assert w['time']==t and w['key']==r['key'] and w['seed']==s
            b[k,[w['p'],w['q']]]=b.new_tensor(w['bb'])
        st=State(replace(graph,h_min_node=b))
        init=history[j:j+1,t].expand(n+1,-1).contiguous()
        hidden=hs[t][j:j+1].repeat(n+1,1,1)
        obs,_=st.observe(init)
        comparisons(st,init,obs,entries)
        raw,log=observe(m,m.bind_graph(st.g,st.top),st,obs,hidden,init)
        if log:
            assert (log['gate']-log['gate'][0]).abs().max()<1e-8
            pure=3.*log['raw'].tanh()
        y=a.propose(init,raw,st.co)
        inside=(y>st.co.lower+1e-10)&(y<st.co.upper-1e-10)
        proj=(y.masked_fill(~st.top.edge_mask,1.)/init.masked_fill(~st.top.edge_mask,1.)).log()
        tau=(raw-proj).masked_fill(~inside,0.).sum(1)/inside.sum(1).clamp_min(1)
        assert ((raw-proj-tau[:,None]).abs()[inside]<1e-8).all()
        volume=a.tv(init,y)
        common=torch.minimum(volume[:1],volume[1:])
        origin=init[1:]
        left,right=y[:1].expand(n,-1),y[1:]
        test=State(graph.slice(list(range(n))))
        args=[b[:1].expand(n,-1),b[1:]]+[torch.tensor([w[k] for w in entries]) for k in ('p','q','recv','give')]
        native=swap_weights(test,right,left,*args,False)
        fixed=swap_weights(test,shorten(origin,right,common),shorten(origin,left,common),*args,True)
        for k,w in enumerate(entries,1):
            u,v=w['recv'],w['give']
            def measure(action):
                d=action[:,u]-action[:,v]
                return two_sided(float(d[0]),float(d[k]))
            score,mat=measure(raw),measure(proj)
            inner=bool(inside[[0,k]][:,[u,v]].all())
            if inner:
                assert abs(score['A']-mat['A'])<1e-8 and abs(score['B']-mat['B'])<1e-8
            moves=(y-init)[[0,k]][:,[u,v]]
            signed=moves*moves.new_tensor([[1,-1],[-1,1]])
            cost=[]
            for l in (0,k):
                a1,a2=float(raw[l,u]),float(raw[l,v])
                cost.append(float(tau[l])-(a1+a2)*.5)
            if arm=='O':
                archived=w['outputs']['both']
                assert max(abs(score[key]-archived['score'][key]) for key in ('A','B'))<1e-8
                assert inner==archived['inner']
            out.append(dict(i=i,index=j,time=t,seed=s,key=w['key'],head=w['head'],panel=panel(i,w),
                p=w['p'],q=w['q'],recv=u,give=v,arm=arm,strict=w['flags'][2],size=w['size'],
                score=score,projected=mat,inner=inner,gate=float(log['gate'][0]) if log else None,
                pure=measure(pure) if log else None,base=measure(log['base']) if log else None,
                tau_minus_center=cost,moves=moves.tolist(),directed=bool(signed.min()>1e-10),
                tv=[float(volume[0]),float(volume[k])],native=item(native,k-1),ray=item(fixed,k-1)))
    return out


@torch.no_grad()
def run(i, trial=False):
    dest=ROOT/f'block{i}.json'
    lock=digest(ROOT/'cases.json')
    if dest.exists() and not trial:
        row=e.read(dest)
        assert row['lock']==lock and row['code']==CODE and row['edges']==digest(dest.with_suffix('.pt'))
        return
    tic=time.monotonic()
    _,src=old_rows(i,False)
    batch=c.inputs(i)['wide']
    rows, pairs, edges=[],[],{}
    with track_gga_calls() as count1:
        for s in (0,1):
            sub=[v for v in src if v['seed']==s and v['task']=='wide']
            result,edges[s]=wide(i,s,batch,sub)
            rows.extend(result)
    with track_gga_calls() as count2:
        for s in (0,1):
            source=records(i,s)
            for arm in 'OS':
                pairs.extend(swaps(i,s,batch,arm,source))
    rec=dict(lock=lock,code=CODE,rows=rows,pairs=pairs,wide_calls=count1.to_dict(),
             swap_calls=count2.to_dict(),secant_systems=len(rows)*2+len(pairs)*2,
             seconds=time.monotonic()-tic)
    if not trial:
        torch.save(edges,dest.with_suffix('.pt'))
        rec['edges']=digest(dest.with_suffix('.pt'))
        write_result(dest,rec)
    print('check' if trial else 'done',i,len(rows),len(pairs),round(rec['seconds'],3),flush=True)


if __name__=='__main__':
    setup()
    mode=sys.argv[1]
    if mode=='seal':
        assert not (ROOT/'cases.json').exists()
        seal()
    else:
        cases=e.read(ROOT/'cases.json')
        assert cases['inputs']==SOURCES
        for s in (0,1):
            for k in 'OS':
                assert cases['weights'][k+str(s)]==a.sha256_tensors(policy(k,s).state_dict())
        if mode=='gate':
            for i in (0,86):
                run(i,True)
            write_result(ROOT/'gate.json',dict(code=CODE,seal=digest(ROOT/'cases.json')))
        elif mode=='all':
            assert e.read(ROOT/'gate.json')==dict(code=CODE,seal=digest(ROOT/'cases.json'))
            with get_context('fork').Pool(12) as pool:
                pool.map(run,JOBS,chunksize=1)
            assert all((ROOT/f'block{i}.json').exists() for i in JOBS)
            print('COMPLETE',len(JOBS))
        else:
            raise ValueError(mode)

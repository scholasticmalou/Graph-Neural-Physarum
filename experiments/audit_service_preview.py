"""Read-only audit of logged proposals. Run under the archived shared-gate launcher."""
from dataclasses import replace
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
DATA = Path('/mnt/data01/Zhangxuheng')
NAME = 'GENFP_SERVICE_PREVIEW_2026-12-14'
sys.path[:0] = [str(DATA/k) for k in ('bioai_service_relapse_20261213_XkkQct',
                'bioai_service_carry_dag_20261213_KK1YW0','bioai_a1v3_20261213_ehvEIh')]
import audit_relapse_flow_split as split
import audit_service_carry_dag as carry
import evaluate_genfp_water_a1_v3 as cities
from evaluate_service_gates import a, c, e, State, model, setup, digest, write_result, track_gga_calls
from src import physical_observables as ph
from src.genfp_service_paths import route
from src.hanoi_hydraulics import HW_KAPPA, _compute_resistance_coeff, _headloss_and_deriv_q

TOL = 1e-4
CITY = dict(hanoi='744e8c91585e34a631d2fe870c4b9af91bdbcb133e6d7f9da23a413882b5bc59',
            pescara='1bfb2a4cce9a3fe7d0afc676f71952056f78efc9e32c9c5744ba7aafc40daf71',
            modena='2a234d2cfe54fd384ee0f46e5ba44d7fcccbda1035faa2832b60584ca7718328')
assert digest(cities.LOCK) == '34a9d4644481bb826b3aa39cc3b988d5d9a7e064f6c9d59a5a39ca1af84ce195'
assert digest(split.ROOT/'events.json') == 'ca62d8cc54895e45ccc01f99550f32759cf8038c2719445f405c273e1ab1cea5'
assert digest(split.ROOT/'split_done.json') == '73bd709407cf6bae0b33688bad245f4398b0ad9630b56fc2b2174740231a226f'
EVENTS = e.read(split.ROOT/'events.json')
STAMP = dict(protocol=digest(ROOT/(NAME+'.md')), code=digest(Path(__file__)), cities=CITY,
             shared=digest(Path('locked.json')), first=digest(carry.FNAME),
             states=digest(split.ROOT/'events.json'), v3=digest(cities.LOCK),
             project=digest(Path(split.__file__)), dag=digest(Path(carry.__file__)))
DT = torch.float64
DIR = ROOT/'shards'


def preview(st, old, y):
    """Only current H, Q, x, requirements and the proposal y are visible here."""
    g, top = st.g, st.top
    flow = carry.dag(old, st)
    x = old['x']
    _, cost, delta = flow.forecast(x, y, st.co)
    scale = (g.effective_res_heads().masked_fill(~top.fixed, -torch.inf).amax(1)
             - g.effective_h_min().masked_fill(~top.free, torch.inf).amin(1)).abs().clamp_min(1e-6)
    room = old['H'] - g.effective_h_min()[:, None]
    pred = room-cost
    scores = dict(amount=x-y, drop=delta.amax(1))
    errors = []
    for name, margin in [('now',room), ('preview',pred)]:
        gap = (.02-margin/scale[:, None, None]).relu().masked_fill(~top.free[:, None],0.)
        src = gap/torch.hypot(gap, gap.new_tensor(.02))
        lam = route(src, old['Q'], old['H'], top.edge_index, top.edge_mask, top.free, downstream=False)
        errors.append(float(((cost*src).sum(2)-(delta*lam).sum(2)).abs().max()))
        peak = lam.amax(1)
        scores[name] = peak/(1+peak)
        scores[name+'_drop'] = (lam*delta.clamp_min(0.)).amax(1)
    assert max(errors)<1e-8
    return room, pred, cost, scores, scale, max(errors), flow.empty


def rank(values, k):
    if float(values[k]) <= 0:
        return None
    return int((values >= values[k]).sum())


def attribution(st, old, nxt, bad):
    # Eliminate the extra conditioning cost of the normal equations near zero flow.
    mask = st.top.edge_mask
    def fields(z):
        resistance = _compute_resistance_coeff(st.co.to_native(z['x']),st.g.lengths,st.g.roughness,mask)
        f, g, _ = _headloss_and_deriv_q(z['Q'],torch.ones_like(resistance),mask)
        return resistance[:,None], f, g
    r, f, g = fields(old)
    r1, f1, g1 = fields(nxt)
    dq = nxt['Q']-old['Q']
    cutoff = 1e-10*torch.maximum(old['Q'].abs(),nxt['Q'].abs())
    stiff = r1*torch.where(dq.abs()>cutoff,(f1-f)/dq,(g+g1)*.5)
    incidence = st.top.full_incidence(DT)
    errors, pieces = [], {}
    for b in bad.any(1).nonzero().flatten().tolist():
        free = st.top.free[b]
        w = stiff[b].masked_fill(~mask[b],1.).rsqrt().masked_fill(~mask[b],0.)
        Q, R = torch.linalg.qr(w[:,:,None]*incidence[b][:,free],mode='reduced')
        transfer = torch.linalg.solve_triangular(R,Q.transpose(1,2),upper=True)
        terms = -transfer*(w*(r1[b]-r[b])*f[b])[:,None]
        err = float(((old['H'][b]-nxt['H'][b])[:,free]-terms.sum(2)).abs().max())
        assert err < 1e-6,err
        errors.append(err)
        for i,p in enumerate(free.nonzero().flatten().tolist()):
            if bad[b,p]:
                pieces[b,p] = terms[:,i]
    return pieces, max(errors), len(errors)*old['Q'].size(1)


def review(st, old, nxt, ids, seed, label, t, result, *, actor='S', tab=None, names=None):
    x, y = old['x'], nxt['x']
    torch.testing.assert_close(a.propose(x,old['act'],st.co),y,atol=1e-11,rtol=0)
    room, pred, cost, scores, scale, dual, empty = preview(st, old, y)
    # Independent retrospective targets. No arrival state enters preview().
    top = st.top
    post = nxt['H'] - st.g.effective_h_min()[:,None]
    start, est, end = [v.amin(1) for v in (room,pred,post)]
    safe = top.free & (start >= -TOL)
    bad = safe & (end < -TOL)
    alert = safe & (est < -TOL)
    band = safe & (est < .02*scale[:,None])
    delta = y-x
    withdraw = top.edge_mask & (delta < -1e-12)
    for b in range(len(x)):
        for v in scores.values():
            v[b].masked_fill_(~withdraw[b],0.)
        row = dict(panel=label, method=actor, seed=seed, key=ids[b], t=t,
                   served=int(safe[b].sum()), bad=int(bad[b].sum()), alert=int(alert[b].sum()),
                   hits=int((bad[b]&alert[b]).sum()), band=int(band[b].sum()),
                   in_band=int((bad[b]&band[b]).sum()), dual=dual, missing=int(empty[b].sum()))
        result['steps'].append(row)
    if not bad.any():
        return
    # Previous exact secant decomposition on equilibrated endpoints, not a score/gradient for the policy.
    parts,err,count = attribution(st,old,nxt,bad)
    result['head_error'] = max(result['head_error'],err)
    result['secants'] += count
    for b,p in bad.nonzero().tolist():
        s = int(post[b,:,p].argmin())
        f = parts[b,p][s]
        inc = top.edge_mask[b] & (delta[b] > 1e-12)
        take = withdraw[b]
        k = int(f.masked_fill(~(inc|take), -torch.inf).argmax())
        assert f[k]>1e-10
        fk = int(f.masked_fill(~take,-torch.inf).argmax())
        pulling = bool(take[k])
        loss = float(f[take].clamp_min(0.).sum())
        local = float(cost[b,s,p])
        signed_drop = float(room[b,s,p]-post[b,s,p])
        entry = dict(panel=label, method=actor, seed=seed, key=ids[b], t=t, user=names[p] if names else p,
                     scenario=s, onset=bool(tab is not None and tab['case'][b,p] and int(tab['onset'][b,p])==t),
                     before=float(room[b,s,p]), after=float(end[b,p]), predicted=float(est[b,p]),
                     hit=bool(alert[b,p]), band=bool(band[b,p]), C=local, Z=signed_drop-local,
                     enough=bool(pred[b,s,p] < -TOL), withdraw_main=pulling,
                     primary_edge=k, primary_m=float(f[k]), withdraw_harm=loss,
                     add_harm=float(f[inc].clamp_min(0.).sum()), n_withdraw=int(take.sum()),
                     take_e=fk, take_m=float(f[fk]) if take.any() else 0.)
        for method, score in scores.items():
            choice = int(score[b].argmax())
            entry[method+'_rank'] = rank(score[b],fk) if take.any() and f[fk]>1e-10 else None
            entry[method+'_pick'] = choice if score[b,choice]>0 else None
            entry[method+'_peak'] = float(score[b,fk]) if take.any() else None
        result['users'].append(entry)


def large(job, result):
    p = split.file(job)
    assert digest(p)==EVENTS['files'][p.name]['sha']
    bundle = torch.load(p,weights_only=True)
    _, g, panel, keys, _ = split.inputs(*job)
    assert keys == bundle['keys']
    st = State(replace(g,h_min_node=panel['wide']))
    for t in range(15):
        review(st,bundle['wide'][t],bundle['wide'][t+1],keys,job[2],f'N352R{job[1]}',t,result,tab=bundle['tab'])
    assert sum(z['onset'] for z in result['users'])==bundle['counts']['case']


def small(i, result):
    # SS is the original S movement. Stored S alone was rescaled to a different TV.
    p = carry.ALLOC/f'block{i}.json'
    assert digest(p)==carry.FROZEN['hashes'][p.name]
    meta=e.read(p)
    assert digest(p.with_suffix('.pt'))==meta['edges']
    cache=torch.load(p.with_suffix('.pt'),weights_only=True)
    group, h, j = e.JOBS[i%20]
    folder=Path(c.inputs.__globals__['TAGS'][i//20])
    src=folder/(group+'.pt')
    assert digest(src)==e.read(folder/'seal.json')[group]['sha']
    block=torch.load(src,weights_only=True)['blocks'][h]
    _,g,_,x=a.case(block,torch.arange(j,j+8),'wide')
    st=State(g)
    old=dict(x=x,**st.solve(x))
    for seed in (0,1):
        saved=cache[seed]
        assert torch.equal(x,saved['x']) and torch.equal(st.top.edge_index,saved['ends'])
        old['act']=saved['S_raw']
        y=a.propose(x,old['act'],st.co)
        nxt=dict(x=y,**st.solve(y))
        cases=[r for r in meta['rows'] if r['seed']==seed]
        assert [r['index'] for r in cases]==list(range(len(x)))
        gap=(-st.stats(nxt)['room']).relu()
        for b,r in enumerate(cases):
            ref=r['cells']['SS']
            assert abs(float(gap[b])-ref['gap'])<1e-7
            assert abs(float(nxt['mean_diss_kw'][b])/ref['power']-1)<1e-8
            assert abs(float(a.tv(x,y)[b])-ref['tv'])<1e-10
        review(st,old,nxt,[r['key'] for r in cases],seed,'N22' if group=='id' else 'N42',0,result)


def tensors(path):
    def row(p):
        x,H,Q=[torch.tensor(p[k],dtype=DT)[None] for k in ('material','head','flow')]
        v=dict(x=x,H=H[:,None],Q=Q[:,None])
        if 'action' in p:
            v['act']=torch.tensor(p['action'],dtype=DT)[None]
        return v
    return [row(p) for p in path]


def hanoi(st, seq, seed, result):
    actor=model('shared',seed)
    assert a.sha256_tensors(actor.state_dict())==cities.SOURCES['S'+str(seed)][2]
    policy=actor.bind_graph(st.g,st.top,0.)
    assert not policy.reads_load_probe
    u,v=st.top.edge_index[0]
    leaf=12
    assert ((u==leaf)|(v==leaf)).sum()==1 and v[11]==leaf and u[11]==11
    tip=11
    previous=None
    prev_in=None
    cell=actor.body.memory
    for t, (old,nxt) in enumerate(zip(seq[:-1],seq[1:],strict=True)):
        x,y=old['x'],nxt['x']
        solution=dict(H=old['H'],Q=old['Q'],dH=old['H'][:,:,u]-old['H'][:,:,v])
        with patch.object(ph,'solve_hazen_williams',return_value=solution):
            obs=a.fields(st.g,st.co,st.top,x)
        logs=[]
        inputs=[]
        actor.sink=logs.append
        hook=cell.register_forward_pre_hook(lambda mod,args: inputs.append(args))
        try:
            action,memory=policy(obs,st.top,previous,st.co,x,seq[0]['x'])
        finally:
            hook.remove()
            actor.sink=None
        log=logs[0]
        assert float(log['gate'])==1.
        torch.testing.assert_close(action,old['act'],atol=1e-11,rtol=0)
        torch.testing.assert_close(a.propose(x,action,st.co),y,atol=1e-11,rtol=0)
        (inp,h0),=inputs
        ir,iz,inn=F.linear(inp,cell.weight_ih,cell.bias_ih).chunk(3,1)
        hr,hz,hn=F.linear(h0,cell.weight_hh,cell.bias_hh).chunk(3,1)
        retain=(iz+hz).sigmoid()
        cand=(inn+(ir+hr).sigmoid()*hn).tanh()
        h=memory[0,:,32:64]
        torch.testing.assert_close(h,retain*h0+(1-retain)*cand,atol=1e-12,rtol=0)
        raw=log['raw'][0]
        act=action[0]
        x,y,lo,hi=x[0],y[0],st.co.lower[0],st.co.upper[0]
        dx=y-x
        upper=hi-y<1.e-10
        lower=y-lo<1.e-10
        free=~(upper|lower)
        tau=(act-(y/x).log())[free].mean()
        proposed=x*(act-tau).exp()
        torch.testing.assert_close(proposed.clip(lo,hi),y,atol=1e-10,rtol=0)
        gain=3*(1-raw.tanh().square())
        tv=float(dx.abs().sum()*.5)
        drop=solution['dH'][0,0]
        margin=float(old['H'][0,0,leaf]-st.g.effective_h_min()[0,leaf])
        k=HW_KAPPA/st.co.exponent
        need=float(x[tip]*((1+margin/drop[tip])**(-1/k)-1)) if -margin<drop[tip] else None
        fixed_drop=drop[tip]*torch.expm1(-k*(y[tip]/x[tip]).log())
        actual=nxt['H'][0,0,leaf]-old['H'][0,0,leaf]
        assert abs(float(nxt['Q'][0,0,tip]-old['Q'][0,0,tip]))<1.e-9
        assert abs(float(actual+fixed_drop-(nxt['H'][0,0,11]-old['H'][0,0,11])))<1.e-7
        def diff(p):
            return float(p.max()-p.min())
        def rms(p):
            return float(p.square().mean().sqrt())
        result['memory'].append(dict(seed=seed,t=t,gap_m=-margin,action_err=float((action-old['act']).abs().max()),
            tv_pct=tv*100,tau=float(tau),span=diff(act),free_span=diff(act[free]),
            w_rms=float(((act[free]-tau).square()*x[free]).sum().sqrt()),
            n_free=int(free.sum()),n_upper=int(upper.sum()),n_lower=int(lower.sum()),
            adv_tip=float(act[tip]-tau),tip_score=float(act[tip]),raw_tip=float(raw[tip]),gain_tip=float(gain[tip]),
            upper_block_pct=float((proposed-y).relu()[upper].sum())*100,
            lower_block_pct=float((y-proposed).relu()[lower].sum())*100,
            free_gain=float(gain[free].mean()),retention=float(retain.mean()),retention_tip=float(retain[tip].mean()),
            z_high=float((retain>.95).double().mean()),write_rms=rms(h-h0),candidate_rms=rms(cand-h0),
            inp_change=None if prev_in is None else rms(inp-prev_in),tip_write_rms=rms(h[tip]-h0[tip]),
            tip_share_pct=float(x[tip])*100,tip_move_pct=float(dx[tip])*100,tip_drop=float(drop[tip]),
            tip_dx_frac=float(dx[tip])/tv,tip_leverage=float(k*drop[tip]),tip_need_pct=None if need is None else 100*need,
            tip_increment_m=-float(fixed_drop),actual_increment_m=float(actual)))
        previous=memory
        prev_in=inp


def city(name,result):
    path=cities.OUT/f'{name}_cpu.json'
    assert digest(path)==CITY[name]
    case=e.read(path)
    assert case['inputs']==digest(cities.LOCK)
    original=Path.cwd()
    try:
        os.chdir(cities.V2)
        graph,adapter,_=cities.ref.original.real(name,'cpu')
    finally:
        os.chdir(original)
    st=SimpleNamespace(g=graph,top=a.prepare_topology(graph),co=adapter.coordinates(graph))
    names=[n['node_id'] for n in case['network']['nodes']]
    assert st.top.edge_index[0].T.tolist()==case['network']['edges']
    assert st.co.upper[0].tolist()==case['upper'] and st.co.lower[0].tolist()==case['lower']
    for r in case['runs']:
        seq=tensors(r['path'])
        if name=='hanoi':
            assert names[12]=='13'
            if r['method']=='S':
                hanoi(st,seq,r['seed'],result)
            continue
        for t in range(15):
            review(st,seq[t],seq[t+1],[name],r['seed'],name,t,result,actor=r['method'],names=names)


@torch.no_grad()
def execute(job):
    which, key=job
    name='_'.join(map(str,(which,*key) if isinstance(key,tuple) else (which,key)))
    out=DIR/(name+'.json')
    if out.exists():
        assert e.read(out)['stamp']==STAMP
        return
    res=dict(stamp=STAMP,steps=[],users=[],memory=[],secants=0,head_error=0.)
    with track_gga_calls() as calls:
        dict(small=small,large=large,city=city)[which](key,res)
    res.update(calls=calls.to_dict())
    assert calls.total_calls==(3 if which=='small' else 0)
    write_result(out,res)
    print(name,len(res['steps']),len(res['users']),calls.total_calls,flush=True)


if __name__=='__main__':
    setup()
    DIR.mkdir(exist_ok=True)
    jobs=[('city',k) for k in CITY]+[('large',k) for k in split.JOBS]+[('small',k) for k in carry.sa.JOBS]
    if sys.argv[1]=='check':
        carry.tree_gate()
        for job in (jobs[0],jobs[1],jobs[3],jobs[-1]):
            execute(job)
    else:
        assert sys.argv[1]=='all'
        with get_context('fork').Pool(10) as pool:
            pool.map(execute,jobs,chunksize=1)
        assert len(list(DIR.glob('*.json')))==len(jobs)==69
        write_result(ROOT/'manifest.json',dict(stamp=STAMP,files={f.name:digest(f) for f in sorted(DIR.glob('*.json'))}))

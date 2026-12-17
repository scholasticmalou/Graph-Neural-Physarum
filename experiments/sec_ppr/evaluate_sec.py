"""Synthetic-only, fixed E12. Keep post-hoc proposal replays out of the policy budget."""
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
import torch

from src.genfp_conditional import correction
from src.hanoi_hydraulics import solve_hazen_williams, WATER_GAMMA_KW
from train_sec import ROOT, ARMS, a, c, e, u, make, params, setup, digest, write_result, trial, track_gga_calls

TOL = 1e-4
LOCK = ROOT/'sealed.json'
OUT = ROOT/'eval'


def load_models():
    sealed = e.read(LOCK)
    assert sealed['gate']==trial.check()
    out = {}
    for arm in ARMS:
        for s in (0,1):
            name = arm+str(s)
            meta = sealed['runs'][name]
            path = ROOT/name/'e12.pt'
            assert digest(path)==meta['weights']
            m = make(arm,s)
            m.load_state_dict(torch.load(path,weights_only=True))
            assert params(m)==meta['state']
            out[arm,s] = m.eval().requires_grad_(False)
    return out


def tv(delta):
    return .5*delta.abs().sum(-1)


def aligned(x,y,z):
    # Compare two realized directions at the smaller of the two projected amounts.
    u,v = y-x,z-x
    common = torch.minimum(tv(u),tv(v))
    def shrink(d):
        return x + d*(common/tv(d).clamp_min(1.e-30))[...,None]
    left,right = shrink(u),shrink(v)
    assert (tv(left-x)-tv(right-x)).abs().max()<1.e-12
    return left,right


def mask_effects(m, g, x, proposal, full, inputs, blind):
    """One-step slot sensitivity on real on-policy states, without hydraulic rescoring."""
    ids = torch.arange(g.batch_size).repeat(15)
    co = a.ADAPTER.coordinates(g.slice(ids))
    output = {}
    # Input layout: hidden[32], shared[5], benefit[2], damage[2], power, flow/drop, box/motion.
    for name,lo,hi in [('need',35,37),('gain',37,39),('harm',39,41),('service',37,41),
                       ('power',41,42),('flow',42,44),('box',44,46),('preview',37,44)]:
        altered = inputs.clone()
        altered[...,lo:hi] = 0.
        score = proposal+correction(m.head(altered).squeeze(-1),proposal)
        shares = a.propose(x.flatten(0,1),score.flatten(0,1),co).reshape_as(x)
        if name=='preview':
            torch.testing.assert_close(shares,blind,rtol=0.,atol=1.e-10)
        output['mask_'+name] = tv(full-shares)
    return output


def offline(g,designs):
    out = {}
    ids = torch.arange(g.batch_size).repeat(15)
    for k,y in designs.items():
        gaps,kw = [],[]
        for idx,x in zip(ids.split(64),y.flatten(0,1).split(64),strict=True):
            sub = g.slice(idx)
            co = a.ADAPTER.coordinates(sub)
            co.require_feasible(x)
            sol = solve_hazen_williams(co.to_native(x),sub)
            gaps.append(sol['H'].amin(1)-sub.effective_h_min())
            kw.append(sol['mean_diss_kw'])
        out[k+'_room'] = torch.cat(gaps).unflatten(0,(15,-1))
        out[k+'_kw'] = torch.cat(kw).unflatten(0,(15,-1))
    return out


@torch.no_grad()
def run(m,case,validate=False):
    old,g,x0,x,critical = case
    co,top = a.ADAPTER.coordinates(g),a.prepare_topology(g)
    hist = 5 if old is not None else 0
    n = len(x)
    captures,reads,logs = [],[],[]
    m.observer = lambda *args: captures.append(args)
    if m.mode=='sec':
        m.monitor = logs.append
    hook = m.head.register_forward_hook(lambda mod,args,z: reads.append(args[0]))
    try:
        with track_gga_calls() as meter:
            start = perf_counter()
            traj = u.t.steps(m,'path',old,g,x0,x)[0]
            dt = perf_counter()-start
    finally:
        hook.remove()
        m.monitor = m.observer = None
    assert len(captures)==len(reads)==hist+15==meter.nominal_calls
    assert meter.other_calls==(hist+15)*int(m.bind_graph(g,top).reads_load_probe)
    assert meter.n1_calls==0
    assert len(logs)==(hist+15)*int(m.mode=='sec')
    fields,shares,proposal,action,_ = zip(*captures[hist:],strict=True)
    x = torch.stack(shares)
    y = torch.stack(traj[1:])
    assert torch.equal(x,torch.stack(traj[:-1]))
    base = torch.stack([a.propose(z,b,co) for z,b in zip(shares,proposal,strict=True)])
    room = [f.service_state[0].amin(1)-g.effective_h_min() for f in fields]
    power = [WATER_GAMMA_KW*(f.hydraulic_pair[0]*f.hydraulic_pair[1]).sum(2).mean(1) for f in fields]
    with track_gga_calls() as end:
        raw = a.water_score(y[-1],co,g,a.ADAPTER)
    assert end.total_calls==1
    # Pull the terminal full state directly for the user-level trace.
    terminal = solve_hazen_williams(co.to_native(y[-1]),g)
    room = torch.stack(room+[terminal['H'].amin(1)-g.effective_h_min()])
    power = torch.stack(power+[terminal['mean_diss_kw']])
    room = room.masked_fill(~top.free[None],0.)
    depth = (-room).relu().amax(-1)
    torch.testing.assert_close(raw['nom_max_deficit'],depth[-1])
    torch.testing.assert_close(raw['nom_diss_kw'],power[-1])
    data = dict(actual_room=room[1:],actual_kw=power[1:],start_room=room[0],start_kw=power[0],
                target=top.free,final_obj=raw['nom_obj'],x=x,actual=y,base=base,
                score=torch.stack(proposal),action=torch.stack(action))
    counter = dict(base=base)
    counter['eq_actual'],counter['eq_base'] = aligned(x,y,base)
    timing = dict(policy_seconds=dt,calls=meter.to_dict(),prefix=hist,batch=n,channels=g.demands.shape[1])
    if logs:
        rec = logs[hist:]
        assert torch.equal(base,torch.stack([f['y'] for f in rec]))
        h = torch.stack(reads[hist:]).clone()
        # Zero only the seven consequence slots. Retain current need, proposed motion and box position.
        h[...,37:44] = 0.
        v = m.head(h).squeeze(-1)
        aa = data['score']+correction(v,data['score'])
        blind = torch.stack([a.propose(z,b,co) for z,b in zip(shares,aa,strict=True)])
        data.update(blind=blind,slots=torch.stack(reads[hist:])[...,32:],
                    anti=torch.stack([v['anti'] for v in rec]))
        counter['blind'] = blind
        data.update(mask_effects(m,g,x,data['score'],y,torch.stack(reads[hist:]),blind))
        pred = torch.stack([(f.service_state[0]+r['dp']).amin(1)-g.effective_h_min()
                            for f,r in zip(fields,rec,strict=True)])
        data['pred_room'] = pred
        data['pred_kw'] = power[:-1]*torch.stack([v['power'] for v in rec])
        timing['sec_seconds'] = [k['timings'] for k in logs]
    with track_gga_calls() as diagnostic:
        data.update(offline(g,counter))
    timing.update(extra_terminal=2,offline=diagnostic.to_dict())
    assert diagnostic.total_batch_scenarios==n*g.demands.size(1)*15*len(counter)
    if validate:
        orig = e.evaluate(m,'path',case,None)
        for j,row in enumerate(orig):
            torch.testing.assert_close(torch.tensor(row['path'],dtype=x.dtype),depth[:,j],atol=1e-8,rtol=1e-8)
            assert abs(row['diss']-power[-1,j])<1.e-8 and row['ok']==bool(depth[-1,j]<=TOL)
            assert abs(row['obj']-raw['nom_obj'][j])<1.e-8
    out = {}
    for k,z in data.items():
        assert torch.isfinite(z).all(),k
        out[k] = z.numpy()
    return out,timing


def panel(i):
    dest = OUT/f'{i}.json'
    if dest.exists():
        meta = e.read(dest)
        assert meta['stamp']==stamp
        assert all(digest(OUT/r['file'])==r['sha'] for r in meta['rows'])
        return
    src = Path('prev/eval')/f'{i}.json'
    assert digest(src)==c.INDEX['delivery']['files'][str(i)]
    prev = e.read(src)
    part,tag,j,h = prev['split'],prev['tag'],prev['j'],prev['head']
    keys = e.read(Path(tag)/'seal.json')[part]['keys'][j:j+8]
    records = []
    for task,case in c.inputs(i).items():
        if task=='loose':
            continue
        for s in (0,1):
            w1 = prev['outputs'][task]['w1'+str(s)]
            old = prev['outputs'][task]['both'+str(s)]
            for arm in ARMS:
                data,clock = run(models[arm,s],case,validate=i in (0,10))
                for r,ref in enumerate(old):
                    assert abs(np.maximum(-data['start_room'][r],0.).max()-ref['start'])<1e-7
                assert params(models[arm,s])==stamp['states'][arm+str(s)]
                f = OUT/f'{i}_{task}_{arm}{s}.npz'
                np.savez_compressed(f,**data)
                record = dict(task=task,arm=arm,seed=s,file=f.name,sha=digest(f),clock=clock)
                for name,rows in [('w1',w1),('old',old)]:
                    record[name] = [{k:u[k] for k in ('ok','obj','diss','clean')} for u in rows]
                records.append(record)
    write_result(dest,dict(i=i,stamp=stamp,tag=tag,split=part,head=h,keys=keys,source=digest(src),rows=records))
    print('panel',i,flush=True)


if __name__=='__main__':
    setup()
    if sys.argv[1]=='smoke':
        # Code path check on train only. No early access to the evaluation panels.
        ids = torch.arange(2)
        for k in ARMS:
            m = make(k,0).eval().requires_grad_(False)
            for h in (0,1):
                batch = u.twins(a.blocks('train')[h],ids,ids,'wide')
                data,clock = run(m,(*batch,None),validate=True)
                print('PASS',k,h,clock['calls'],clock['offline'])
    elif sys.argv[1]=='score':
        models = load_models()
        OUT.mkdir(exist_ok=True)
        stamp = dict(code=digest(Path(__file__)),seal=digest(LOCK),
                     states={k+str(s):params(m) for (k,s),m in models.items()})
        with get_context('fork').Pool(int(sys.argv[2])) as pool:
            pool.map(panel,range(100),chunksize=1)
        write_result(ROOT/'evaluated.json',dict(stamp=stamp,files={str(i):digest(OUT/f'{i}.json') for i in range(100)}))
        print('EVALUATED 100')
    else:
        raise ValueError(sys.argv[1])

"""Sealed microvascular evaluation: static, held-out persistent damage, mixed-boundary anatomy."""
from multiprocessing import get_context
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch

from genfp_micro_o import physics, feasible_anatomy, solve, metric, rollout
from run_micro_o import (ROOT, SEEDS, data, start, archive, init, read, save, sources, TOL,
                         sha256_file, sha256_tensors)

ENGINEERING=('stay','shear','metabolic','conducted','unit')
DIR=ROOT/'assessment'
LOCK=ROOT/'sealed.json'


def population():
    seal=read(LOCK)
    out={}
    for s in SEEDS:
        meta=seal[str(s)]
        assert meta['code']==sources()
        p=ROOT/f'o{s}'/meta['file']
        assert sha256_file(p)==meta['weights']
        m=init(s)
        m.load_state_dict(torch.load(p,weights_only=True))
        out['o'+str(s)]=m.requires_grad_(False).eval()
    return out


def damaged(g,events):
    ids=torch.tensor([r['graph_idx'] for r in events])
    idx=torch.tensor([r['occluded_edge'] for r in events])
    batch=g.slice(ids)
    occ=torch.zeros_like(batch.edge_mask)
    occ.scatter_(1,idx[:,None],True)
    assert not (occ & batch.capillary_mask).any()
    assert (batch.edge_mask&occ).sum()==len(events)
    return batch,occ


@torch.no_grad()
def alignment(raw):
    co=raw.coordinates()
    aligned=feasible_anatomy(raw)
    x0,x1=start(raw),start(aligned)
    changed=(raw.d_init<raw.d_min)&raw.edge_mask
    assert int(changed.sum())==3
    assert torch.allclose(raw.d_init[changed],x0.new_full((3,),3.15))
    assert torch.equal(aligned.q_min_capillary,raw.q_min_capillary)
    assert torch.equal(aligned.budget,raw.budget)
    co.require_feasible(x1)
    assert (aligned.d_init[aligned.edge_mask]>=3.5-1e-10).all()
    states=[]
    for m in (raw,aligned):
        sol=physics.solve_microvascular_flow(m.d_init,m)
        power,total=metric(sol,m)
        states.append(dict(feasible=bool(sol['cap_feasible'][0]),gap=float(sol['max_cap_deficit'][0]),
                      unmet=int((sol['cap_deficit']>TOL).sum()),power=float(power[0]),obj=float(total[0]),
                      min_d=float(m.d_init.min()),residual=float(sol['mass_residual'][0])))
    assert int(raw.capillary_mask.sum())==553
    result=dict(raw=states[0],aligned=states[1],num_edges=int(raw.edge_mask.sum()),
                targets=int(raw.capillary_mask.sum()),volume=float(raw.budget[0]),
                moved_pct=float((x0-x1).abs().sum()*50),added_volume=float((x1-x0)[changed].sum()*raw.budget[0]),
                indices=changed[0].nonzero().flatten().tolist(),
                before=raw.d_init[changed].tolist(),after=aligned.d_init[changed].tolist(),
                volume_error=float((co.to_shares(aligned.d_init).sum()-1.).abs()),
                fingerprint=sha256_tensors({'x':x1}))
    return aligned,result


@torch.no_grad()
def one_method(arm,g,occ):
    """Capture every physical state, including the exact same archived reference calls."""
    co=g.coordinates()
    solver=physics.solve_microvascular_flow
    states=[]
    positions=[]
    calls=0
    duplicate=arm in ('shear','metabolic','conducted')

    def collect(d,graph,**kwargs):
        nonlocal calls
        sol=solver(d,graph,**kwargs)
        calls+=1
        if not duplicate or calls%2:
            positions.append(co.to_shares(d.detach()))
            states.append({k:v.detach() for k,v in sol.items() if k in (
                'dissipation','Q','cap_feasible','mass_residual','max_cap_deficit','cap_deficit')})
        return sol

    start_time=time.monotonic()
    with patch.object(physics,'solve_microvascular_flow',collect):
        if arm in models:
            for record in rollout(models[arm],g,occ):
                pass
            final=record.x
        elif arm=='stay':
            final=start(g)
            solve(g,co,final,occ)
        elif arm=='unit':
            result=physics.run_microvascular_mirror_descent(g,steps=15,lr=.25,occluded_edge_mask=occ)
            final=result['final_shares']
        else:
            result=physics.run_pries_secomb_adaptation(g,steps=15,k_metabolic=0. if arm=='shear' else 2.,
                k_conducted=3. if arm=='conducted' else 0.,use_conducted=arm=='conducted',occluded_edge_mask=occ)
            final=result['final_shares']
    seconds=time.monotonic()-start_time
    if arm=='stay':
        states=states*16
        positions=positions*16
    assert len(states)==16 and calls==(1 if arm=='stay' else 32 if duplicate else 16)
    torch.testing.assert_close(final,positions[-1],atol=1e-11,rtol=1e-11)
    torch.testing.assert_close(start(g),positions[0],atol=1e-11,rtol=1e-11)
    obj,power=[],[]
    for i,(state,x) in enumerate(zip(states,positions,strict=True)):
        co.require_feasible(x)
        assert state['mass_residual'].max()<1e-6
        p,j=metric(state,g)
        assert torch.isfinite(j).all() and (j>0).all()
        obj.append(j)
        power.append(p)
        if arm in ENGINEERING and arm!='stay':
            torch.testing.assert_close(j,j.new_tensor(result['history'][i]['total']),atol=1e-9,rtol=1e-9)
    obj=torch.stack(obj,1)
    power=torch.stack(power,1)
    deficit=torch.stack([z['cap_deficit'] for z in states],1)
    xy=torch.stack(positions,1)
    moves=(xy[:,1:]-xy[:,:-1]).abs().sum(-1)*.5
    net=(xy[:,-1]-xy[:,0]).abs().sum(1)*.5
    gap=deficit.amax(2)
    bad=deficit>TOL
    good=~bad.any(2)
    ever_new=bad[:,1:]&~bad[:,0:1]
    out=[]
    for j in range(g.batch_size):
        first=next((t for t,v in enumerate(good[j]) if bool(v)),None)
        best=min((t for t in range(16) if good[j,t]),key=lambda t:float(obj[j,t]),default=None)
        out.append(dict(ok=bool(good[j,-1]),first=first,best=best,best_obj=None if best is None else float(obj[j,best]),
             obj=float(obj[j,-1]),power=float(power[j,-1]),gap=float(gap[j,-1]),area=float(gap[j,1:].sum()),
             unmet=int(bad[j,-1].sum()),targets=int(g.capillary_mask[j].sum()),lost=bool(ever_new[j].any()),
             cumulative=float(moves[j].sum()),net=float(net[j]),calls=calls,grad_calls=16 if arm=='unit' else 0,
             gap_t=gap[j].tolist(),obj_t=obj[j].tolist(),power_t=power[j].tolist(),unmet_t=bad[j].sum(1).tolist(),
             new_t=ever_new[j].sum(1).tolist(),moves=moves[j].tolist(),final=final[j].tolist(),
             unmet_ids=bad[j,-1].nonzero().flatten().tolist()))
    return dict(rows=out,seconds=seconds,calls=calls,scenarios=calls*g.batch_size,
                residual=max(float(z['mass_residual'].max()) for z in states))


def evaluate(tag):
    out=DIR/(tag+'.json')
    if out.exists():
        assert read(out)['stamp']==stamp
        return
    events=None
    alignment_data=None
    name=tag.removeprefix('event_')
    if tag=='anatomy':
        g,alignment_data=alignment(physics.MicrovascularBatch(**pack['real_holdout_secomb']))
        occ=None
    elif tag.startswith('event_'):
        events=pack['thrombosis_events'][name]
        g,occ=damaged(data(pack,name),events)
    else:
        g,occ=data(pack,name),None
    runs={}
    for arm in (*ENGINEERING,*models):
        r=one_method(arm,g,occ)
        runs[arm]=r
        if events is not None:
            for z,ev in zip(r['rows'],events,strict=True):
                assert abs(z['gap_t'][0]-ev['post_thrombosis_max_deficit_nl_min'])<1.e-7
        for z,b in zip(r['rows'],runs['stay']['rows'],strict=True):
            assert abs(z['obj_t'][0]-b['obj_t'][0])<1.e-6
        print(tag,arm,sum(z['ok'] for z in r['rows']),g.batch_size,round(r['seconds'],3),flush=True)
    if tag=='id_24':
        for arm,count,gap in [('shear',0,5.2142),('conducted',14,3.2052),('unit',12,.4513)]:
            assert sum(r['ok'] for r in runs[arm]['rows'])==count
            assert abs(sum(r['gap'] for r in runs[arm]['rows'])/24-gap)<.0001
    if tag=='event_id_24':
        for arm,count in [('shear',0),('conducted',0),('unit',6)]:
            assert sum(r['ok'] for r in runs[arm]['rows'][:12])==count
    assert all(sha256_tensors(m.state_dict())==hashes[k] for k,m in models.items())
    save(out,dict(stamp=stamp,events=events,tag=tag,alignment=alignment_data,runs=runs))


if __name__=='__main__':
    torch.set_num_threads(1)
    pack=archive()
    DIR.mkdir(exist_ok=True)
    models=population()
    hashes={k:sha256_tensors(m.state_dict()) for k,m in models.items()}
    stamp=dict(seal=sha256_file(LOCK),code=sha256_file(Path(__file__)),hashes=hashes)
    jobs=['id_24','ood_42','equal_pressure_24','event_id_24','event_ood_42']
    with get_context('fork').Pool(5) as pool:
        pool.map(evaluate,jobs)
    evaluate('anatomy')
    print('EVALUATION VERIFIED',stamp)

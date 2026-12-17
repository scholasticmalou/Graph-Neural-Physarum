"""Five existing synthetic panels and fixed A1-v3 nominal evaluation. No tuning."""
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
import os
import sys
from unittest.mock import patch

import torch
from train_single_o_pair import (ROOT, ARMS, c, e, a, make, setup, check, digest, write_result,
                                 params, track_gga_calls)

V3=Path('/mnt/data01/Zhangxuheng/bioai_a1v3_20261213_ehvEIh')
sys.path.append(str(V3))
import evaluate_genfp_water_a1_v3 as prior
from src import neural_physarum_v2 as npv
ref=prior.ref
OUT=ROOT/'eval'
LOCK=ROOT/'sealed.json'


def frozen(device):
    orig=check()
    meta=e.read(LOCK)
    assert meta['gate']==orig
    models={}
    for name in ARMS:
        for seed in (0,1):
            key=name+str(seed)
            record=meta['runs'][key]
            path=ROOT/key/'e12.pt'
            assert digest(path)==record['weights']
            m=make(name,seed)
            m.load_state_dict(torch.load(path,weights_only=True))
            assert params(m)==record['state']
            models[name,seed]=m.eval().requires_grad_(False).to(device)
    return models


def stored(path):
    if path.exists():
        assert e.read(path)['stamp']==stamp
        return True
    return False


@torch.no_grad()
def panel(i):
    path=OUT/f'panel{i}.json'
    if stored(path):
        return
    src=Path('prev/eval')/f'{i}.json'
    assert digest(src)==c.INDEX['delivery']['files'][str(i)]
    old=e.read(src)
    keys=e.read(Path(old['tag'])/'seal.json')[old['split']]['keys']
    blocks=c.inputs(i)
    results=[]
    for task in old['outputs']:
        if task=='loose':
            continue
        batch=blocks[task]
        _,g,_,x,_=batch
        h=old['head']
        for s in (0,1):
            base=old['outputs'][task]
            rows={k:base[k+str(s)] for k in ('w1','both')}
            for arm in ARMS:
                with track_gga_calls() as calls:
                    out=e.evaluate(models[arm,s],'path',batch,None)
                assert not calls.n1_calls
                rows[arm]=out
            for j in range(len(x)):
                values={arm:entries[j] for arm,entries in rows.items()}
                assert max(abs(z['start']-values['both']['start']) for z in values.values())<1e-7
                for row in values.values():
                    assert len(row['path'])==16 and row['ok']==(row['path'][-1]<=1e-4)
                results.append(dict(tag=old['tag'],key=keys[old['j']+j],size=old['split'].split('_')[-1],
                                    seed=s,head=h,task=task,results=values))
    write_result(path,dict(stamp=stamp,i=i,source=digest(src),rows=results))
    print('panel',i,len(results),flush=True)


def diagnosis(case, city, row):
    nodes=case['network']['nodes']
    previous=set()
    for state in row['path']:
        bad={n['node_id'] for n in nodes if not n['reservoir']
             and state['head'][n['index']]<n['required_m']-ref.TOL}
        worst=min((n for n in nodes if not n['reservoir']),
                  key=lambda n:state['head'][n['index']]-n['required_m'])
        state['new_ids']=sorted(bad-previous) if state['t'] else []
        state['bad_ids']=sorted(bad)
        state['worst_id']=worst['node_id']
        assert len(bad)==state['nodes_below']
        previous=bad
    for p,q in zip(row['path'][:-1],row['path'][1:],strict=True):
        x,y,act,lo,hi=[torch.tensor(z,dtype=torch.double) for z in
                        (p['material'],q['material'],p['action'],case['lower'],case['upper'])]
        free=(y>lo+1e-10)&(y<hi-1e-10)
        assert free.any()
        tau=(act-(y/x).log())[free].mean()
        torch.testing.assert_close((x*(act-tau).exp()).clip(lo,hi),y,atol=1e-9,rtol=0)
        p.update(free_span=float(act[free].max()-act[free].min()),n_free=int(free.sum()),price=float(tau),
                 movement_pct=float(50*(x-y).abs().sum()))
        if city=='hanoi':
            assert nodes[12]['node_id']=='13' and case['network']['edges'][11]==[11,12]
            p.update(tip_rank=int(1+(act[free]>act[11]).sum()) if free[11] else None,
                     tip_advantage=float(act[11]-tau),tip_delta_pct=float((y[11]-x[11])*100),
                     tip_upper=bool(y[11]>=hi[11]-1e-10))


@torch.no_grad()
def evaluate_city(city):
    device=next(iter(models.values())).head.net[0].weight.device.type
    assert device=='cpu' or city=='balerma'
    case_path=OUT/f'{city}_{device}.json'
    if stored(case_path):
        return
    os.chdir(prior.V2)
    old=e.read(V3/'out'/f'{city}_cpu.json')
    assert old['inputs']==stamp['v3']
    graph,adapter,_=ref.original.real(city,device)
    assert asdict(adapter)==old['adapter'] and adapter.lambda_fail==0
    chart=adapter.coordinates(graph)
    top=ref.prepare_topology(graph)
    if device=='cpu':
        assert ref.network_map(city,graph)==old['network'] and chart.lower[0].tolist()==old['lower']
        assert chart.upper[0].tolist()==old['upper']
    rows=[]
    for (mode,seed),m in models.items():
        dest=OUT/f'{city}_{device}_{mode}{seed}.json'
        if stored(dest):
            rows.append(e.read(dest)['row'])
            continue
        bound=m.bind_graph(graph,top,0.)
        with patch.object(npv,'observe',prior.full_state):
            with track_gga_calls() as calls:
                path=ref.rollout(bound,chart,graph,steps=15,topology=top)
            timing=ref.timed(bound,chart,graph,top,15,device,path)
            assert timing['calls_per_run']==calls.to_dict()
            assert torch.equal(path.shares[0],ref.uniform_native_shares(chart))
            if city=='balerma':
                first=ref.rollout(bound,chart,graph,steps=1,topology=top)
                assert torch.equal(first.shares[1],path.shares[1])
                timing['first']=ref.timed(bound,chart,graph,top,1,device,first)
        if device=='cpu':
            row=ref.audit_path(m,mode,seed,graph,adapter,top,path,[])
            for z,act in zip(row['path'][:-1],path.actions,strict=True):
                z['action']=act[0].tolist()
            for k in ('head','material','total','g'):
                assert row['path'][0][k]==old['runs'][0]['path'][0][k]
            row.update(calls=calls.to_dict(),timing=timing)
            diagnosis(old,city,row)
        else:
            row=dict(method=mode,seed=seed,timing=timing)
        assert params(m)==e.read(LOCK)['runs'][mode+str(seed)]['state']
        write_result(dest,dict(stamp=stamp,row=row))
        rows.append(row)
        print('city',city,device,mode,seed,row.get('first_service'),timing['median_ms'],flush=True)
    item=dict(stamp=stamp,runs=rows,device=device,city=city)
    if device=='cpu':
        original=[]
        for r in old['runs']:
            if r['method']=='O':
                diagnosis(old,city,r)
                original.append(r)
        item.update(network=old['network'],budget=old['budget'],adapter=old['adapter'],lower=old['lower'],
                    upper=old['upper'],reference=original)
    write_result(case_path,item)


if __name__=='__main__':
    setup()
    stage=sys.argv[1]
    assert stage in ('panel','cities','cuda')
    OUT.mkdir(exist_ok=True)
    models=frozen('cuda' if stage=='cuda' else 'cpu')
    stamp=dict(lock=digest(LOCK),code=digest(Path(__file__)),v3=digest(prior.LOCK))
    assert stamp['v3']=='34a9d4644481bb826b3aa39cc3b988d5d9a7e064f6c9d59a5a39ca1af84ce195'
    if stage=='panel':
        with get_context('fork').Pool(16) as pool:
            pool.map(panel,range(100),chunksize=1)
        print('PANELS DONE')
    else:
        assert all((OUT/f'panel{i}.json').exists() for i in range(100))
        assert ref.sha256_file(prior.V2/ref.LOCK)=='baa4e1f498fa9ec63d7acc277233093006327b2bc63842fbffe0740cfd84f1bb'
        prev=os.getcwd()
        os.chdir(prior.V2)
        assert ref.inventory()==ref.read(ref.LOCK)
        os.chdir(prev)
        if stage=='cities':
            with get_context('fork').Pool(5) as pool:
                pool.map(evaluate_city,ref.CITIES)
        else:
            evaluate_city('balerma')
        print('VERIFIED',stage,digest(LOCK))

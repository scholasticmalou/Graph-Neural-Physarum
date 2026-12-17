"""Fresh unfiltered native sizes. Tasks and feasible witnesses sealed before S inference."""
from pathlib import Path
from dataclasses import replace
from multiprocessing import get_context
import time
import sys

import networkx as nx
import torch
from audit_service_resolution import (ROOT, STAMP, State, TOL, a, e, digest, write_result,
                                      track_gga_calls, model, rollout, setup)
from freeze_demand_release import construct, uniform_native_shares, topology_keys
from src.hanoi_hydraulics import HW_BETA, generate_synthetic_water_dataset, WaterNetworkBatch

SIZES=(22,42,80,160,352)
JOBS=[(n,j) for n in reversed(SIZES) for j in range(4)]
LOCK=ROOT/'scale_lock.json'
GEN=ROOT/'geometries'
OUT=ROOT/'scale'
CODE=digest(Path(__file__))


def graphs(raw,r):
    row=torch.arange(raw.batch_size)
    order=[raw.res_idx]
    mask=raw.effective_res_mask().clone()
    gap=torch.full_like(raw.coords[...,0],torch.inf)
    for _ in range(r-1):
        dist=(raw.coords-raw.coords[row,order[-1]][:,None]).square().sum(-1)
        gap=torch.minimum(gap,dist)
        site=gap.masked_fill(mask,-1.).argmax(1)
        mask[row,site]=True
        order.append(site)
    g=replace(raw,res_mask=mask,demands=raw.demands.masked_fill(mask[:,None],0.))
    st=State(g)
    x=uniform_native_shares(st.co)
    zero=st.solve(x)['H'].masked_fill(~st.top.free[:,None],torch.inf).amin((1,2))
    multiplier=((g.res_head-66)/(g.res_head-zero)).pow(HW_BETA)
    g=replace(g,non_bridge_mask=st.top.admissible_closure,demands=g.demands*multiplier[:,None,None],
              res_heads_node=g.effective_res_heads())
    h=g.res_heads_node.clone()
    diff=torch.where(row%2==0,-15.,15.).double()
    h[row,order[0]]+=diff
    h[row,order[1]]-=diff
    varied=replace(g,res_heads_node=h)
    return g,varied


def morphology(g,row):
    mask=g.effective_res_mask()[row]
    network=nx.Graph()
    network.add_edges_from(g.edge_index[row,:,g.edge_mask[row]].T.tolist())
    d=nx.multi_source_dijkstra_path_length(network,mask.nonzero().flatten().tolist(),weight=None)
    distances=[d[i] for i in range(g.num_nodes) if not mask[i]]
    return dict(nodes=g.num_nodes,pipes=int(g.edge_mask[row].sum()),users=len(distances),
                mean_hops=sum(distances)/len(distances),max_hops=max(distances),
                branches=sum(n>=3 for _,n in network.degree()),loops=network.number_of_edges()-g.num_nodes+1)


def task(g,z):
    st=State(g)
    users=st.top.free
    H,W=z['H'],z['W']
    diff=W-H
    safe=torch.where(users,torch.minimum(H,W)-3.,g.effective_h_min())
    wide=torch.where(users&(diff>.002),H+(.8*diff).clamp_max(2.),safe)
    eligible=users&(diff>=2.01)
    target=H.masked_fill(~eligible,torch.inf).argmin(1)
    tight=safe.clone()
    for j,t in enumerate(target.tolist()):
        if not eligible[j].any():
            continue
        ids=(users[j]&(diff[j]>=0)).nonzero().flatten()
        ids=ids[ids!=t]
        near=ids[H[j,ids].argsort()[:int(users[j].sum())//4]]
        tight[j,near]=H[j,near]-(.05+.05*(j%5))
        tight[j,t]=H[j,t]+2
    valid={}
    for key,b in [('tight',tight),('wide',wide)]:
        ok=((b>=0)|~users).all(1)&((b>H+TOL)&users).any(1)
        assert ((W>=b-1.e-8)|~users).all()
        valid[key]=ok
    return dict(graph=vars(g),start=z['start'],x=z['x'],w=z['w'],wide=wide,tight=tight,
                valid=valid,physical=H,witness=W,geometry=[morphology(g,i) for i in range(len(g.node_mask))])


@torch.no_grad()
def generate(job):
    n,j=job
    dest=GEN/f'{n}_{j}.pt'
    clock=time.monotonic()
    seed=6300000+1000*n+j
    if not dest.exists():
        with track_gga_calls() as ledger:
            raw=generate_synthetic_water_dataset(4,n,n,num_scenarios=2,seed=seed,dtype=torch.float64)
            keys=list(topology_keys(raw))
            packs={}
            for count in (2,4):
                for h,g in enumerate(graphs(raw,count)):
                    assert list(topology_keys(g))==keys
                    z=construct(g)
                    if h==0:
                        st=State(g)
                        level=st.solve(z['start'])['H'].masked_fill(~st.top.free[:,None],torch.inf).amin((1,2))
                        assert (level-66).abs().max()<1e-6
                    packs[count,h]=task(g,z)
        temp=dest.with_suffix('.part')
        torch.save(dict(packs=packs,keys=keys,seed=seed,code=CODE,calls=ledger.to_dict()),temp)
        temp.replace(dest)
    data=torch.load(dest,weights_only=True)
    assert data['code']==CODE and data['seed']==seed
    counts={k:sum(int(v['valid'][k].sum()) for v in data['packs'].values()) for k in ('tight','wide')}
    print('frozen',n,j,counts,round(time.monotonic()-clock,2),flush=True)
    return dict(seed=seed,keys=data['keys'],path=dest.name,sha=digest(dest),counts=counts,calls=data['calls'])


def seal():
    prior=e.read(ROOT/'resolution_done.json')
    assert prior['stamp']==STAMP
    assert not LOCK.exists()
    GEN.mkdir(exist_ok=True)
    with get_context('fork').Pool(12) as pool:
        records=pool.map(generate,JOBS,chunksize=1)
    keys=[k for v in records for k in v['keys']]
    used=set()
    for folder in ('independent','confirm','final','next','holdout'):
        for item in e.read(Path(folder)/'seal.json').values():
            used.update(item['keys'])
    for row in e.read(Path('frozen.json')).values():
        used.update(row['keys'])
    from train_genfp_boundary_heads import load_panels
    for pair in load_panels(Path('panels.pt'),'cpu')[0].values():
        used.update(topology_keys(pair[0]))
    for item in e.read(Path('/mnt/data01/Zhangxuheng/bioai_risk_gate_20261213_dzLT73/graphs.json'))['items']:
        used.update(item['keys'])
    for item in e.read(Path('/mnt/data01/Zhangxuheng/bioai_warning_20261213_PCK2DY/fresh/seal.json'))['fresh']:
        used.update(item['keys'])
    assert len(keys)==len(set(keys))==80 and not used.intersection(keys)
    write_result(LOCK,dict(code=CODE,prior=digest(ROOT/'resolution_done.json'),stamp=STAMP,
                  weights={str(s):a.sha256_tensors(model('shared',s).state_dict()) for s in (0,1)},
                  excluded=len(used),records={p['path']:p for p in records}))
    print('GEOMETRY LOCKED',len(keys),len(used),digest(LOCK),flush=True)


@torch.no_grad()
def run(job):
    n,j,r,h=job
    path=OUT/f'{n}_{j}_{r}_{h}.json'
    lock=digest(LOCK)
    if path.exists():
        assert e.read(path)['lock']==lock
        return
    tic=time.monotonic()
    key=f'{n}_{j}.pt'
    source=e.read(LOCK)['records'][key]
    assert digest(GEN/key)==source['sha']
    data=torch.load(GEN/key,weights_only=True)
    panel=data['packs'][r,h]
    full=WaterNetworkBatch(**panel['graph'])
    rows=[]
    with track_gga_calls() as calls:
        for name in ('nominal','tight','wide'):
            ids=list(range(4)) if name=='nominal' else panel['valid'][name].nonzero().flatten().tolist()
            if not ids:
                continue
            g=full.slice(ids)
            initial=panel['start'][ids]
            if name=='nominal':
                batch=(None,g,initial,initial,None)
                proof=None
            else:
                challenge=replace(g,h_min_node=panel[name][ids])
                batch=(g,challenge,initial,panel['x'][ids],None)
                st=State(challenge)
                w=panel['w'][ids]
                x=panel['x'][ids]
                users=st.top.free
                H=st.solve(x)['H'].amin(1)
                W=st.solve(w)['H'].amin(1)
                b=challenge.effective_h_min()
                proof=(W-b).masked_fill(~users,torch.inf).amin(1)
                assert (proof>=-TOL).all()
                burden=((H<b-TOL)&users).sum(1)/users.sum(1).double()
                assert (burden>0).all()
                if name=='tight':
                    assert (((H<b-TOL)&users).sum(1)==1).all()
                    assert ((b-H).masked_fill(~users,-torch.inf).amax(1)-2).abs().max()<1e-7
            for s in (0,1):
                m=model('shared',s)
                result,_=rollout(m,batch)
                for t,i in enumerate(ids):
                    z=result[t]
                    assert len(z['room'])==16 and len(z['power'])==16
                    initial_bad=0. if proof is None else float(burden[t])
                    if proof is None:
                        assert z['room'][0]>=-TOL
                    rows.append(dict(task=name,key=data['keys'][i],index=j*4+i,seed=s,head=h,reservoirs=r,
                        **panel['geometry'][i],initial_bad=initial_bad,
                        proof=None if proof is None else float(proof[t]),out=z))
    write_result(path,dict(lock=lock,rows=rows,seconds=time.monotonic()-tic,calls=calls.to_dict()))
    print('done',job,len(rows),round(time.monotonic()-tic,1),flush=True)


if __name__=='__main__':
    setup()
    if sys.argv[1]=='seal':
        seal()
    elif sys.argv[1]=='run':
        meta=e.read(LOCK)
        assert meta['code']==CODE and meta['stamp']==STAMP
        assert meta['prior']==digest(ROOT/'resolution_done.json')
        for s in (0,1):
            assert a.sha256_tensors(model('shared',s).state_dict())==meta['weights'][str(s)]
        OUT.mkdir(exist_ok=True)
        jobs=[(n,j,r,h) for n,j in JOBS for r in (2,4) for h in (0,1)]
        with get_context('fork').Pool(16) as pool:
            pool.map(run,jobs,chunksize=1)
        files={p.name:digest(p) for p in sorted(OUT.glob('*.json'))}
        assert len(files)==len(jobs)==80
        write_result(ROOT/'scale_done.json',dict(files=files,seal=digest(LOCK)))
        print('SCALE',digest(ROOT/'scale_done.json'))
    else:
        raise ValueError(sys.argv[1])

"""Synthetic-only frozen Sec-PPR inputs, with identities preserved across both readouts."""
import sys
from multiprocessing import get_context
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
NAME = 'GENFP_COORD_BRANCH_2026-12-14'
SEC = Path('/mnt/data01/Zhangxuheng/bioai_sec_ppr_20261214_AjBIfT')
sys.path.insert(0,str(SEC))
from train_sec import a, c, e, u, params, make, trial, digest, setup, write_result, track_gga_calls
from run_genfp_water_w1_independent import topology_keys
from src.hanoi_hydraulics import solve_hazen_williams, WATER_GAMMA_KW

CACHE = ROOT/'cache'
assert digest(SEC/'sealed.json')=='a0686323e80c9b9d8e649a077ad2cca7a425ea6ac7ed299561adfd5f7d24d7e5'
SEAL = e.read(SEC/'sealed.json')
TASKS = ('tight','wide','loose','nominal')


def source():
    return {str(f):digest(f) for f in (
        ROOT/(NAME+'.md'),Path(__file__),SEC/'sealed.json',Path('train.pt'),Path('panels.pt'))}


def load(s,device='cpu'):
    meta = SEAL['runs']['sec'+str(s)]
    path = SEC/('sec'+str(s))/'e12.pt'
    assert digest(path)==meta['weights']
    m = make('sec',s)
    m.load_state_dict(torch.load(path,weights_only=True))
    assert params(m)==meta['state']
    return m.eval().requires_grad_(False).to(device)


def bank():
    graphs = {}
    for h,block in enumerate(a.blocks('train')):
        ids = torch.arange(64)
        for mode in ('wide','tight'):
            graphs[h,mode] = a.case(block,ids,mode)
        old,_,x0,x = graphs[h,'wide']
        graphs[h,'loose'] = old,old,x0,x
    for h,g in enumerate(u.c.normal('train')):
        graphs[h,'nominal'] = u.t.nominal(g,torch.arange(64))
    return graphs


def compact(obs,x,act,final,slots,h,monitor,chart):
    p,q,m = obs.service_state
    return dict(x=x,y=monitor['y'],z=a.propose(x,final,chart),a0=act,action=final,
                hidden=h,phys=obs.edge[...,:5],slots=slots,pressure=p,flow=q,margin=m,
                dp=monitor['dp'],power=(q*obs.hydraulic_pair[1]).sum(2).mean(1)*WATER_GAMMA_KW)


@torch.no_grad()
def replay(m,batch):
    old,g,x0,x = batch
    co = a.ADAPTER.coordinates(g)
    inputs,records = [],[]
    m.monitor = inputs.append
    def capture(module,args,output):
        inputs[-1]['h'] = args[0][...,:32]
    hook = m.head.register_forward_hook(capture)
    def observe(obs,x,act,final,slots):
        z = inputs[-1]
        records.append(compact(obs,x,act,final,slots,z['h'],z,co))
    m.observer = observe
    try:
        with track_gga_calls() as calls:
            path = u.t.steps(m,'path',old,g,x0,x)[0]
    finally:
        m.monitor = m.observer = None
        hook.remove()
    assert len(records)==15+5*int(old is not None)
    obs = {k:torch.stack([v[k] for v in records[-15:]],1) for k in records[-1]}
    assert torch.equal(obs['x'],torch.stack(path[:-1],1))
    assert torch.equal(obs['z'],torch.stack(path[1:],1))
    assert not calls.n1_calls and calls.nominal_calls==len(records)
    terminal = solve_hazen_williams(co.to_native(path[-1]),g)
    room = torch.cat((obs['pressure'][:,1:].amin(2),terminal['H'].amin(1)[:,None]),1)
    obs['ref_room'] = room-g.effective_h_min()[:,None]
    obs['ref_kw'] = torch.cat((obs['power'][:,1:],terminal['mean_diss_kw'][:,None]),1)
    assert all(torch.isfinite(z).all() for z in obs.values())
    return obs,calls.to_dict()


def record(case):
    seed,h,mode = case
    file = CACHE/f'{seed}_{h}_{mode}.pt'
    old,g,x0,x = graphs[h,mode]
    keys = list(topology_keys(g))
    assert len(set(keys))==len(keys)==64
    chunks,ledger = [],[]
    for i in range(0,64,8):
        sl = slice(i,i+8)
        sub = (None if old is None else old.slice(sl),g.slice(sl),x0[sl],x[sl])
        batch,clock = replay(models[seed],sub)
        chunks.append(batch)
        ledger.append(clock)
    block = {k:torch.cat([v[k] for v in chunks]) for k in chunks[0]}
    assert params(models[seed])==SEAL['runs'][f'sec{seed}']['state']
    tmp = file.with_suffix('.temp')
    torch.save(block,tmp)
    tmp.replace(file)
    print(file.name,block['flow'].shape,flush=True)
    return file.name,dict(sha=digest(file),keys=keys,ledger=ledger)


if __name__=='__main__':
    setup()
    assert SEAL['gate']==trial.check()
    CACHE.mkdir(exist_ok=True)
    graphs = bank()
    models = [load(s) for s in (0,1)]
    blocked = {k for tag in c.TAGS for v in e.read(Path(tag)/'seal.json').values()
               if isinstance(v,dict) for k in v.get('keys',[])}
    assert len(blocked)>=200
    keys = {k for _,g,_,_ in graphs.values() for k in topology_keys(g)}
    assert not keys&blocked
    jobs = [(s,h,t) for s in (0,1) for h in (0,1) for t in TASKS]
    with get_context('fork').Pool(8) as pool:
        rec = dict(pool.map(record,jobs))
    write_result(ROOT/'frozen.json',dict(code=source(),files=rec,train=len(keys),excluded=len(blocked)))
    print('FROZEN',len(keys),len(blocked),len(rec))

"""Offline Sec-PPR intervention on correctly anticipated damage only."""
from collections import defaultdict, Counter
from pathlib import Path
import csv
import sys
import time
from multiprocessing import get_context
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
SOURCE = Path('/mnt/data01/Zhangxuheng/bioai_sec_ppr_20261214_AjBIfT')
sys.path.insert(0,str(SOURCE))
from train_sec import c,e,a,digest,write_result,setup,track_gga_calls
from src.hanoi_hydraulics import solve_hazen_williams
from witness import response,solve_direction,ray_limit,span

NAME = 'GENFP_SEC_REPAIR_2026-12-14'
OUT = ROOT/'shards'
THREATS = SOURCE/'GENFP_SEC_PPR_2026-12-14_THREATS.csv'
INDEX = SOURCE/'evaluated.json'
TOL = 1.e-4
ALPHAS = (.25,.5,.75,1.,1.125,1.25,1.5,1.75,2.,2.5,3.,4.,6.,8.,12.,16.,24.,32.,48.,64.)
RADII = (.5,1.,2.,4.,8.)
assert digest(INDEX)=='73dc31c8bd5969e426862d7ac1a98b2bb6e80c70e0aef1ca03453300847597f9'
assert digest(SOURCE/'sealed.json')=='a0686323e80c9b9d8e649a077ad2cca7a425ea6ac7ed299561adfd5f7d24d7e5'
assert digest(THREATS)=='5d54a8912fed5897c7f2992f3c90ce385617c08989929be36c2cb447a2a3292c'
LOCK = e.read(INDEX)
STAMP = {v.name:digest(v) for v in (Path(__file__),ROOT/'witness.py',ROOT/(NAME+'.md'),THREATS,INDEX)}
ITEMS = defaultdict(lambda:defaultdict(list))
with THREATS.open(encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        if row['alarm']=='True':
            ITEMS[int(row['panel'])][int(row['seed']),int(row['offset']),int(row['step'])-1].append(row)
assert sum(map(len,ITEMS.values()))==458
assert sum(len(r) for group in ITEMS.values() for r in group.values())==537


def gather(i):
    header = SOURCE/'eval'/f'{i}.json'
    assert digest(header)==LOCK['files'][str(i)]
    hdr = e.read(header)
    assert digest(Path('prev/eval')/header.name)==hdr['source']
    _,g,_,_,_ = c.inputs(i)['wide']
    data = {}
    for row in hdr['rows']:
        if row['task']=='wide' and row['arm']=='sec':
            f = SOURCE/'eval'/row['file']
            assert digest(f)==row['sha']
            with np.load(f) as z:
                data[row['seed']] = dict(z)
    cases = []
    samples = defaultdict(list)
    for (seed,j,t),hits in sorted(ITEMS[i].items()):
        z = data[seed]
        for name in ('x','base','actual','score','action','base_room','actual_room','pred_room','base_kw','actual_kw'):
            samples[name].append(z[name][t,j])
        samples['current_room'].append(z['actual_room'][t-1,j] if t else z['start_room'][j])
        samples['current_kw'].append(z['actual_kw'][t-1,j] if t else z['start_kw'][j])
        users = [int(row['node']) for row in hits]
        assert all(k['key']==hdr['keys'][j] for k in hits)
        assert np.array_equal(z['target'][j],(g.node_mask & ~g.effective_res_mask())[j].numpy())
        assert all(abs(float(v['base'])-z['base_room'][t,j,int(v['node'])])<1.e-10 for v in hits)
        cases.append(dict(panel=i,tag=hdr['tag'],head=hdr['head'],seed=seed,offset=j,step=t+1,
                          key=hdr['keys'][j],users=users,id=f'{i}:{seed}:{j}:{t+1}'))
    return g.slice([v['offset'] for v in cases]),cases,{k:torch.from_numpy(np.stack(v)) for k,v in samples.items()}


def state(g,co,x):
    co.require_feasible(x,atol=2.e-10)
    sol = solve_hazen_williams(co.to_native(x),g)
    return sol,sol['H']-g.effective_h_min()[:,None],sol['mean_diss_kw']


def gate(g,co,top,y,J,power):
    # Central differences in the interior for derivative verification only.
    u = torch.cos(torch.arange(y.numel(),dtype=y.dtype).reshape_as(y))*y
    u = u-u.sum(1,keepdim=True)*y
    step = 1.e-5
    p,q = [solve_hazen_williams(co.to_native(y+a*step*u),g) for a in (1.,-1.)]
    true = (p['H']-q['H'])/(2*step)
    est = (J@u[:,None,:,None]).squeeze(-1)
    fact = (p['mean_diss_kw']-q['mean_diss_kw'])/(2*step)
    app = (power*u).sum(-1)
    err = float(((est-true).abs()/(1.+true.abs())).max())
    perr = float(((app-fact).abs()/(1.+fact.abs())).max())
    assert err<2.e-4 and perr<2.e-5,(err,perr)
    return [err,perr]


def probes(g,co,top,cases,q,margin,J,pk):
    X,Y,Z = [q[k] for k in ('x','base','actual')]
    snapshots = defaultdict(list)
    ids = torch.arange(len(X))
    for k in ALPHAS:
        if k>16 or k==1.:
            continue
        score = (q['score']+k*(q['action']-q['score'])).clamp(-3.,3.)
        for j,v in enumerate(a.propose(X,score,co)):
            snapshots[j].append(('score',k,v.numpy().copy(),None))
    for j,case in enumerate(cases):
        mask = top.edge_mask[j].numpy()
        x,y,z,lo,hi = [v[j].numpy()[mask] for v in (X,Y,Z,co.lower,co.upper)]
        d = z-y
        r = float(np.abs(d).sum()/2)
        assert r>1.e-10
        m = margin[j].numpy()
        jac = J[j].numpy()[:,:,mask]
        users = top.free[j].numpy()
        start,old,end,est = [q[k][j].numpy() for k in ('current_room','base_room','actual_room','pred_room')]
        h = np.array(case['users'])
        assert set(h)==set(np.flatnonzero(users&(start>=-TOL)&(old<-TOL)&(est<-TOL)))
        required = users & (np.maximum.reduce([start,old,end])>=-TOL)
        inputs = m[:,required].reshape(-1)
        jacobian = jac[:,required,:].reshape(len(inputs),-1)
        limit = ray_limit(x,y,z,lo,hi)
        case.update(radius=r,limit=limit,whole=float(abs(x-z).sum()*.5),
                    power=float(q['actual_kw'][j]),base_power=float(q['base_kw'][j]),
                    initial_power=float(q['current_kw'][j]),protected=np.flatnonzero(required).tolist(),
                    first_order=(m+jac@d).min(0)[h].tolist(),base_gap=old[h].tolist(),
                    actual_gap=end[h].tolist(),est_gap=est[h].tolist(),before=start[h].tolist())
        def put(name,k,v,proxy=None):
            w = np.zeros_like(mask,dtype=float)
            w[mask] = v
            snapshots[j].append((name,float(k),w,proxy))
        put('actual',1.,z)
        for k in sorted(set([a for a in ALPHAS if a!=1 and a<limit-1e-9]+([limit] if limit>1+1.e-7 else []))):
            put('ray',k,y+k*d)
        case['status'] = {}
        for mode,f in [('both',k) for k in RADII]+[(k,1.) for k in ('receive','release','limited','power')]:
            w,code,proxy = solve_direction(x,y,z,lo,hi,inputs,jacobian,pk[j].numpy()[mask],f*r,mode)
            case['status'][mode+str(f)] = code
            if w is not None:
                put(mode,f,w,proxy)
    return snapshots


def measure(g,top,cases,q,candidates):
    counts = Counter()
    designs = []
    owners = []
    for j,case in enumerate(cases):
        case['results'] = []
        for name,k,w,proxy in candidates[j]:
            owners.append((j,name,k,proxy))
            designs.append(w)
    results = defaultdict(list)
    for begin in range(0,len(owners),64):
        part = owners[begin:begin+64]
        idx = [p[0] for p in part]
        sub = g.slice(idx)
        co = a.ADAPTER.coordinates(sub)
        w = torch.tensor(np.array(designs[begin:begin+64]))
        x = q['x'][idx]
        ratio = (w.masked_fill(~co.edge_mask,1.)/x.masked_fill(~co.edge_mask,1.)).log()
        high,low = ratio.amax(1),ratio.amin(1)
        assert (high-low<=6.+1.e-7).all()
        act = ratio-.5*(high+low)[:,None]
        torch.testing.assert_close(a.propose(x,act.clamp(-3.,3.),co),w,rtol=0,atol=2.e-9)
        _,heads,pw = state(sub,co,w)
        room = heads.amin(1)
        assert torch.isfinite(room).all() and torch.isfinite(pw).all()
        for row,(j,name,k,proxy) in enumerate(part):
            case = cases[j]
            live = top.free[j].numpy()
            targeted = case['users']
            required = np.zeros_like(live)
            required[case['protected']] = True
            rest = required.copy()
            rest[targeted] = False
            y,z = q['base'][j],q['actual'][j]
            amount = float((w[row]-y).abs().sum()*.5)
            travel = float((w[row]-x[row]).abs().sum()*.5)
            if name!='score':
                assert abs(amount-case['radius']*k)<2.e-10
            m = room[row].numpy()
            short = m < -TOL
            if name=='actual':
                assert abs(pw[row].item()-case['power'])<1.e-6
                assert np.max(np.abs(q['actual_room'][j].numpy()[live]-m[live]))<1.e-7
            u = (w[row]-y)/max(amount,1.e-15)
            v = (z-y)/case['radius']
            angle = float(.5*(u-v).abs().sum())
            if name=='ray':
                assert angle<1.e-7
            case['results'].append(dict(arm=name,k=k,index=begin+row,amount=amount,travel=travel,
                ratio=amount/case['radius'],angle=angle,kw=float(pw[row]),
                target=m[targeted].tolist(),new=int((short&rest).sum()),
                guard=bool(not (short&required).any()),ok=bool(not(short&live).any()),
                shortage=int((short&live).sum()),min_guard=float(m[required].min()),
                minimum=float(m[live].min()),proxy=proxy,span=float(high[row]-low[row])))
            counts[name]+=1
        results['room'].append(room.numpy())
        results['power'].append(pw.numpy())
    arr = dict(w=np.stack(designs),room=np.concatenate(results['room']),kw=np.concatenate(results['power']))
    arr.update({k:q[k].numpy() for k in ('x','base','actual','current_room','base_room','actual_room')})
    arr['users'] = top.free.numpy()
    return arr,dict(counts)


@torch.no_grad()
def run(i,gate_only=False):
    start = time.monotonic()
    dest = OUT/f'{i}.json'
    path = dest.with_suffix('.npz')
    if not gate_only and dest.exists():
        task = e.read(dest)
        assert task['stamp']==STAMP and digest(path)==task['data']
        return
    g,cases,q = gather(i)
    co,top = a.ADAPTER.coordinates(g),a.prepare_topology(g)
    x,y,z = q['x'],q['base'],q['actual']
    for key,w in [('score',y),('action',z)]:
        torch.testing.assert_close(a.propose(x,q[key],co),w,rtol=0,atol=1.e-10)
    with track_gga_calls() as count:
        sol,marg,kw = state(g,co,y)
        _,initial,kw0 = state(g,co,x)
        for name,h,p in [('current',initial,kw0),('base',marg,kw)]:
            assert (h.amin(1)-q[name+'_room'])[top.free].abs().max()<1.e-7
            assert (p-q[name+'_kw']).abs().max()<1.e-6
        J,pk = response(g,co,top,y,sol)
        if gate_only:
            return gate(g,co,top,y,J,pk)
        candidates = probes(g,co,top,cases,q,marg,J,pk)
        data,counts = measure(g,top,cases,q,candidates)
    np.savez_compressed(path,**data)
    ledger = count.to_dict()
    assert ledger['total_batch_scenarios']==2*(2*len(cases)+len(data['kw']))
    write_result(dest,dict(stamp=STAMP,cases=cases,counts=counts,data=digest(path),ledger=ledger,
                           seconds=time.monotonic()-start))
    print(i,len(cases),len(data['kw']),flush=True)


if __name__=='__main__':
    setup()
    OUT.mkdir(exist_ok=True)
    indices = sorted(ITEMS)
    if sys.argv[1]=='gate':
        idx = sorted({next(j for j in indices if e.JOBS[j%20][0:2]==(tag,h))
                      for tag in ('id','ood') for h in (0,1)})
        results = [run(i,True) for i in idx]
        write_result(ROOT/'gate.json',dict(stamp=STAMP,shards=idx,errors=results))
        print('GATE',idx,results)
    elif sys.argv[1]=='run':
        assert e.read(ROOT/'gate.json')['stamp']==STAMP
        with get_context('fork').Pool(int(sys.argv[2])) as pool:
            pool.map(run,indices,chunksize=1)
        write_result(ROOT/'finished.json',dict(stamp=STAMP,files={str(i):digest(OUT/f'{i}.json') for i in indices}))
        print('VERIFIED',len(indices))
    else:
        raise ValueError(sys.argv[1])

"""Frozen synthetic state audit. Run from the existing frozen-checks directory on lab."""
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import tarfile

import numpy as np
import torch

from audit_frozen_paths import State, a, e, policies, setup, shard
from src.hanoi_hydraulics import track_gga_calls


ROOT = Path(__file__).resolve().parent
ARCH = Path('control/location_evidence.tar.gz')
REF = 'e0ac023db5d42036f687eacfc438eecc55da9d9a61f877f24f717399205f1680'
NAMES = ('gap', 'tolerance', 'band')
TOL, BAND, EPS = 1e-4, .02, 1e-8
EVIDENCE = {}


def source(room, scale, users):
    m = room / scale
    v = np.maximum(np.stack((-m, -m-TOL/scale, BAND-m)), 0.)
    return (v / np.hypot(v, BAND)) * users


def trace_flow(edges, users, h, q, valid):
    """Trace unit sources simultaneously for attribution. Each column is one user's signal."""
    u, v = edges
    up = np.where(q > 0, u, v)
    down = np.where(q > 0, v, u)
    dh = h[up] - h[down]
    live = valid & (q != 0.) & (dh > 0.)
    inconsistent = valid & (q != 0.) & (dh <= 0.)
    if np.any(inconsistent) and np.max(-dh[inconsistent]) > 1e-7:
        raise ValueError('Non-passive edge')
    incoming = [[] for _ in users]
    for k in np.flatnonzero(live):
        incoming[down[k]].append(k)
    arrival = np.diag(users.astype(float))
    K = np.zeros((len(q), len(h)))
    stranded = np.zeros(len(h))
    for i in h.argsort():
        if not users[i]:
            continue
        idx = incoming[i]
        if not idx:
            stranded += arrival[i]
            continue
        total = sum(abs(q[k]) for k in idx)
        for k in idx:
            K[k] = (abs(q[k])/total) * arrival[i]
            arrival[up[k]] += K[k]
    residue = float(np.max(abs(arrival[~users].sum(0)+stranded-users.astype(float))))
    assert residue < 1e-12 and np.all(K >= 0.) and np.max(K) <= 1+1e-12
    assert not np.any(K[np.flatnonzero(live), up[live]]) and not np.any(K[~valid])
    return K, up, down, dh, live, incoming, residue, int(inconsistent.sum()), int((stranded > 0).sum())


def checks():
    edges = np.array([[0,1,1,2,0],[1,2,3,3,0]])
    users = np.array([False,True,True,True,False])
    valid = np.array([True,True,True,True,False])
    h = np.array([100.,99.,50.,49.,0.])
    q = np.array([1.,.01,.99,0.,0.])
    k = trace_flow(edges,users,h,q,valid)[0]
    assert np.array_equal(k[:,2],[1.,1.,0.,0.,0.])
    assert np.array_equal(k[:,1],[1.,0.,0.,0.,0.])
    split = np.array([[0,4,1,2,0],[1,1,2,3,0]])
    h[4] = 150.
    q = np.array([.99,.01,1.,.2,0.])
    k = trace_flow(split,users,h,q,valid)[0]
    np.testing.assert_allclose(k[:,2],[.99,.01,1.,0.,0.])
    assert np.array_equal(k, trace_flow(split[::-1],users,h,-q,valid)[0])
    perm = np.array([3,0,4,2,1])
    ep = np.array([1,3,2,4,0])
    k2 = trace_flow(np.argsort(perm)[split[:,ep]],users[perm],h[perm],q[ep],valid[ep])[0]
    np.testing.assert_allclose(k2,k[ep][:,perm],atol=1e-14)
    assert not source(np.ones(5),10.,users).any()
    assert not source(np.zeros(5),10.,users)[:2].any()
    assert not trace_flow(split,users,h,np.zeros(5),valid)[0].any()
    # Same two disjoint paths, identical urgency; only a position-aware signal changes order.
    arms = np.array([[0,0,1,2],[1,2,3,4]])
    active = np.array([False,True,True,True,True])
    kernel = trace_flow(arms,active,np.array([10.,9.,8.,6.,3.]),np.ones(4),np.ones(4,bool))[0]
    assert kernel[0,3] == kernel[1,4] == 1 and kernel[0,4] == kernel[1,3] == 0
    print('Passed: passive tree, multi-inlet dilution, node/edge permutations, orientation, padding, zero flow, zero margin, branches')


def prepare():
    assert e.digest(ARCH) == REF
    with tarfile.open(ARCH) as f:
        names = {m.name: f.extractfile(m).read() for m in f if m.isfile()}
    for file in ('audit_frozen_paths.py','audit_frozen_locations.py'):
        assert Path(file).read_bytes()==names[file]
    seals = json.loads(names['control/physics_seal.json'])
    for name, checksum in seals.items():
        raw = names['physics/'+name]
        assert sha256(raw).hexdigest()==checksum
        physical = json.loads(raw)['data']
        actions = json.loads(names['actions/'+name])['data']
        chosen = {r['index']:r for r in json.loads(names['control/witness_'+name])['data']}
        for r, ar in zip(physical,actions,strict=True):
            assert all(r[k]==ar[k] for k in ('key','index','time','seed','head','tags','relost','ok'))
            assert [z['q'] for z in r['pairs']]==[z['q'] for z in ar['responses']]
            r['strict'] = [(z,v) for z,v in zip(r['pairs'],ar['responses'],strict=True) if z['flags'][2]]
            r['chosen'] = chosen.get(r['index']) if 'cut' in r['tags'] else None
            EVIDENCE[name,r['index'],r['time']] = r
    assert len(seals)==80


def kernel_at(meta, state, result, j, x, obs, near, counts):
    g, top = state.g, state.top
    users, valid = top.free[j].numpy(), top.edge_mask[j].numpy()
    edges = top.edge_index[j].numpy()
    H,Q = result['H'][j].numpy(), result['Q'][j].numpy()
    b = g.effective_h_min()[j].numpy()
    room = H.min(0)-b
    scale = max(1e-6,abs(g.effective_res_heads()[j].numpy()[top.fixed[j].numpy()].max()-b[users].min()))
    assert np.max(abs(obs.service_margin[j].numpy()[users]-room[users]/scale)) < 1e-12
    d = source(room,scale,users)
    worst = H==H.min(0)
    scenario = worst/worst.sum(0)
    K = np.zeros((len(valid),len(users)))
    start_near = len(near)
    for s,(h,q) in enumerate(zip(H,Q,strict=True)):
        k, up, down, dh, live, incoming, err, bad, stranded = trace_flow(edges,users,h,q,valid)
        K += k*scenario[s]
        counts['max_error'] = max(counts['max_error'],err)
        counts['discarded'] += bad
        counts['stranded'] += stranded
        counts['live_edges'] += int(live.sum())
        counts['outgoing_checked'] += int((live & users[up]).sum())
        if d[0].max()==0:
            continue
        low = np.median(abs(q[valid]))
        high = np.median(abs(dh[valid]))
        for v in np.flatnonzero(worst[s] & (d[0]>0)):
            for f in incoming[v]:
                weight = k[f,v]
                gain = weight*scenario[s,v]*d[0,v]
                assert weight>0 and (len(incoming[v])>1 or weight==1.)
                near.append(dict(**meta,scenario=s,user=int(v),edge=int(f),n_in=len(incoming[v]),
                                 small=bool(abs(q[f])<=low and dh[f]>=high),flow=abs(q[f]),drop=dh[f],
                                 power_density=abs(q[f])*dh[f]/x[f],room=room[v],scale=scale,
                                 source=d[0,v],share=weight,direct=gain,local=abs(float(obs.node[j,v,0])),
                                 outdegree=int((live & (up==v)).sum())))
    total = K @ d[0]
    for row in near[start_near:]:
        r = total[row['edge']]
        assert r >= row['direct']-1e-12
        row['net_direct'] = float(bounded(r)-bounded(max(0.,r-row['direct'])))
    return d, K, room, scale


def bounded(r):
    return r/(1.+r)


def witness(meta, record, K, d, room, scale, state, j, obs, infer, scores, x, rows):
    p = record['p']
    assert abs(room[p]-record['room'])<1e-7 and meta['key']==record['key']
    pairlist = record['strict']
    if not pairlist:
        return
    chart = a.ADAPTER.coordinates(state.g.slice([j] * (2 * (1 + len(NAMES)))))
    for item, ref in pairlist:
        q, r, f = item['q'],item['recv'],item['give']
        A,B,C,D = item['service']
        assert min(A,D)>=-TOL and max(B,C)<-TOL
        b = state.g.effective_h_min()[j].numpy()
        pair = [p,q]
        swapped_b = b.copy()
        swapped_b[pair] = item['bb']
        users = state.top.free[j].numpy()
        assert abs(b[users].min()-swapped_b[users].min())<1e-8
        alt_room = room+b-swapped_b
        assert np.max(abs(alt_room[pair]-room[pair[::-1]]))<1e-7
        # Reuse the exact margin permutation validated in the original physical archive.
        new = d.copy()
        new[:,pair] = d[:,pair[::-1]]
        assert np.max(abs(source(alt_room,scale,users)-new))<1e-6
        mod = replace(obs,node=obs.node.clone(),service_margin=obs.service_margin.clone())
        mod.node[j,pair,:2] = obs.node[j,pair[::-1],:2]
        mod.service_margin[j,pair] = obs.service_margin[j,pair[::-1]]
        alt = infer(mod)[0][j]
        old = scores[j]
        assert abs(float(old[r]-old[f])-ref['old_score_pair'])<1e-7
        assert abs(float(alt[r]-alt[f])-ref['new_score_pair'])<1e-7
        R = np.stack((d@K.T,new@K.T))
        Z = bounded(R)
        coeff = (K[r,p]-K[f,p])-(K[r,q]-K[f,q])
        diff = R[:,:,r]-R[:,:,f]
        assert np.max(abs(diff[0]-diff[1]-coeff*(d[:,p]-d[:,q])))<1e-11
        action = torch.stack([old,alt])[:,None,:]+old.new_tensor(np.concatenate([np.zeros_like(Z[:,:1]),Z],axis=1))
        design = a.propose(x[j:j+1], action.flatten(0,1), chart).reshape_as(action)
        values = design[:,:,[r,f]]
        ratio = (values[:,:,0]/values[:,:,1]).log().numpy()
        inner = ((values>chart.lower[0,[r,f]]+1e-10)&(values<chart.upper[0,[r,f]]-1e-10)).all(-1).all(0)
        assert bool(inner[0])==ref['interior'] and abs(float(ratio[1,0]-ratio[0,0])-ref['ratio'])<1e-7
        chosen = record['chosen']
        selected = chosen is not None and chosen['q']==q
        if selected:
            assert (p,r,f)==(chosen['p'],chosen['recv'],chosen['give'])
        immediate = selected and chosen['original']['immediate'][1]>=-TOL
        terminal = selected and chosen['original']['terminal'][1]>=-TOL
        for mode,tag in enumerate(NAMES):
            signal = Z[:,mode,r]-Z[:,mode,f]
            a0,a1 = (action[:,mode+1,r]-action[:,mode+1,f]).tolist()
            if inner[mode+1]:
                assert abs((a1-a0)-(ratio[1,mode+1]-ratio[0,mode+1]))<1e-8
            rows.append(dict(**meta,tag=' '.join(record['tags']),relost=record['relost'],ok=record['ok'],
                             p=p,q=q,recv=r,give=f,selected=selected,room=room[p],scale=scale,
                             immediate=immediate,terminal=terminal,krp=K[r,p],krq=K[r,q],kfp=K[f,p],kfq=K[f,q],
                             component_delta=float(abs(Z[0,mode,[r,f]]-Z[1,mode,[r,f]]).max()),
                             interior=ref['interior'],base_delta=ref['ratio'],base_score=ref['old_score_pair'],
                             mode=tag,dp=d[mode,p],dq=d[mode,q],kernel_diff=coeff,raw_delta=diff[0,mode]-diff[1,mode],
                             orig=signal[0],swap=signal[1],action0=a0,action1=a1,
                             ratio_delta=ratio[1,mode+1]-ratio[0,mode+1],still_interior=bool(inner[mode+1])))


@torch.no_grad()
def replay(job):
    i, s = job
    raw, keys, cases = shard(i)
    w, m = policies(s)
    states, near, pairs = [], [], []
    counts = Counter()
    for task, (old,g,x0,start,_) in cases.items():
        st = State(g)
        for arm,actor in ([('w1',w),('converged',m)] if task=='nominal' else [('converged',m)]):
            ref = raw['outputs'][task][arm+str(s)]
            bound = actor.bind_graph(g,st.top)
            x = start
            with track_gga_calls() as calls:
                h = None if old is None else a.prefix(actor,old,x0,x,st.co,st.top)
                for t in range(15):
                    obs,sol = st.observe(x)
                    context = actor.load_projection(bound.physical_slots(obs,st.co,x))
                    def infer(view):
                        return actor(view,st.top,h,bound.base.weight,None,nominal_node_context=bound.base.node_context,
                                     nominal_edge_context=context)
                    scores,next_h = infer(obs)
                    y = a.propose(x,scores,st.co)
                    with track_gga_calls() as extra:
                        signals = []
                        for j,key in enumerate(keys):
                            meta = dict(shard=i,key=key,index=j,seed=s,task=task,arm=arm,head=raw['head'],size=raw['split'],t=t)
                            d,K,room,scale = kernel_at(meta,st,sol,j,x[j].numpy(),obs,near,counts)
                            gap = room[st.top.free[j].numpy()].min()
                            assert abs(max(0.,-gap)-ref[j]['path'][t])<1e-7
                            z = bounded(d@K.T)
                            signals.append(z)
                            rec = dict(**meta,room=gap,scale=scale)
                            for k,tag in enumerate(NAMES):
                                rec[tag] = float(z[k].max())
                                if not d[k].any():
                                    assert not z[k].any()
                            states.append(rec)
                            if task=='wide':
                                entry = EVIDENCE.get((f'{i}_{s}.json',j,t))
                                if entry is not None:
                                    witness(meta,entry,K,d,room,scale,st,j,obs,infer,scores,x,pairs)
                        for zz in scores.new_tensor(np.stack(signals)).unbind(1):
                            silent = (zz==0).all(1)
                            if silent.any():
                                audit = a.propose(x,scores+zz,st.co)
                                assert torch.equal(y[silent],audit[silent])
                    assert extra.total_calls == 0
                    x,h = y,next_h
            steps = 15+5*int(old is not None)
            assert calls.nominal_calls==steps and calls.other_calls==steps*int(bound.reads_load_probe) and calls.n1_calls==0
            counts['replay_full'] += calls.nominal_calls
            counts['replay_empty'] += calls.other_calls
            counts['extra_gga'] += extra.total_calls
            torch.testing.assert_close(x,x.new_tensor([r['final'] for r in ref]),rtol=1e-8,atol=1e-10)
    dest=ROOT/'shards'/f'{i}_{s}.json'
    dest.write_text(json.dumps(dict(states=states,near=near,pairs=pairs,counts=counts),allow_nan=False))
    print(job,len(states),len(near),len(pairs),flush=True)


if __name__=='__main__':
    setup()
    checks()
    prepare()
    (ROOT/'shards').mkdir(exist_ok=True)
    if sys.argv[1]=='all':
        with get_context('fork').Pool(10) as pool:
            pool.map(replay, [(i,s) for i in range(80) for s in (0,1)], chunksize=1)
    else:
        for i,s in [(0,0),(9,1),(10,0),(79,1)]:
            replay((i,s))

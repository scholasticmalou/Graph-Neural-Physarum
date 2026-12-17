"""Synthetic fixed-state water experiments: seal physical witnesses before reading actor responses."""
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
import json
import sys

import numpy as np
import torch
from scipy.sparse.csgraph import shortest_path

from audit_frozen_paths import State, a, e, policies, setup, shard, step, write_result
from src.genfp_global_service import service_features
from src.hanoi_hydraulics import track_gga_calls


TOL = 1e-4
SHARDS = [(i, s) for i in range(80) if i % 20 < 10 for s in (0, 1)]


def cuts(row):
    first = row['first_service']
    if first is not None:
        for t in range(first, 15):
            if row['path'][t+1] > TOL:
                return t
    return first if first is not None and first < 15 else 14


def snapshots(i, seed):
    raw, keys, cases = shard(i)
    old, g, x0, x, _ = cases['wide']
    m = policies(seed)[1]
    st = State(g)
    bound = m.bind_graph(g, st.top)
    h = a.prefix(m, old, x0, x, st.co, st.top)
    rows = raw['outputs']['wide'][f'converged{seed}']
    ks = [cuts(r) for r in rows]
    for t in range(15):
        obs, sol = st.observe(x)
        depth = (-st.stats(sol)['room']).clamp_min(0.)
        torch.testing.assert_close(depth, x.new_tensor([row['path'][t] for row in rows]), atol=1e-8, rtol=1e-8)
        for j, k in enumerate(ks):
            if k == t or t == 14:
                tags = (['cut'] if t == k else []) + (['t14'] if t == 14 else [])
                yield dict(index=j, seed=seed, key=keys[j], head=raw['head'], size=raw['split'],
                           time=t, tags=tags, ok=rows[j]['ok'], relost=rows[j]['relost']), (
                           g.slice([j]), x[j:j+1], h[j:j+1], m)
        x, h = step(bound, st, obs, h, x)
    torch.testing.assert_close(x, x.new_tensor([r['final'] for r in rows]), rtol=1e-8, atol=1e-10)


def batch_heads(st, x, designs):
    """Each design is a new set of shares on the same hydraulic graph."""
    powers, heads = [], []
    for z in designs.split(48):
        live = State(st.g.slice(torch.zeros(len(z), dtype=torch.long)))
        sol = live.solve(z)
        heads.append(sol['H'].amin(1))
        powers.append(sol['mean_diss_kw'])
    return torch.cat(heads).numpy(), torch.cat(powers).numpy()


def hydraulic_pairs(g, x, hidden, m):
    st = State(g)
    sol = st.solve(x)
    h = sol['H'].amin(1)[0].numpy()
    b = g.effective_h_min()[0].numpy()
    users = st.top.free[0].numpy()
    valid = g.edge_mask[0].numpy()
    ends = g.edge_index[0].numpy()
    supply = float(g.effective_res_heads().masked_fill(~st.top.fixed, -torch.inf).max())
    elev = np.zeros_like(b) if g.elevations is None else g.elevations[0].numpy()
    low = b[users].min()
    room = h-b
    p = int(np.where(users,room,np.inf).argmin())
    adj = np.zeros((len(b),len(b)), dtype=bool)
    adj[ends[0,valid],ends[1,valid]] = True
    adj |= adj.T.copy()
    dist = shortest_path(adj,directed=False,unweighted=True)
    d = np.minimum(dist[:,ends[0]],dist[:,ends[1]])
    free = torch.minimum(x-st.co.lower,st.co.upper-x)[0].numpy()
    candidates = []
    counts = dict(distinct=0, admissible=0, far=0, screened=0)
    for q in np.where(users)[0]:
        if abs(room[q]-room[p]) < 1e-6 or p == q:
            continue
        counts['distinct'] += 1
        bp = b.copy()
        bp[[p,q]] = h[[p,q]] - room[[q,p]]
        if abs(bp[users].min()-low)>1e-9 or np.any(bp[[p,q]] < elev[[p,q]]-1e-9) or np.any(bp[[p,q]] > supply+1e-9):
            continue
        counts['admissible'] += 1
        far = np.where(valid & (d[p]>=3) & (d[q]>=3) & (free>1e-8))[0]
        if len(far)<2:
            continue
        counts['far'] += 1
        candidates.append((int(q),bp,far))
    ans = dict(p=p,room=float(room[p]), counts=counts, pairs=[])
    if not candidates:
        return ans
    # Balanced differences against a common donor estimate pairwise slopes.
    active = np.where(valid & (free>1e-8))[0]
    anchor = active[free[active].argmax()]
    delta = np.minimum(1e-6, .2*np.minimum(free[active],free[anchor]))
    shift = x.repeat(len(active),1)*0.
    shift[np.arange(len(active)),active] += torch.from_numpy(delta)
    shift[:,anchor] -= torch.from_numpy(delta)
    hz,_ = batch_heads(st,x,torch.cat((x+shift,x-shift)))
    slopes = np.zeros((x.shape[1],len(h)))
    slopes[active] = (hz[:len(active)]-hz[len(active):])/(2*delta[:,None])
    wits, tests = [], []
    for q,bp,far in candidates:
        ii,jj = np.triu_indices(len(far),1)
        ei,ej = far[ii],far[jj]
        gain_p = slopes[ei,p]-slopes[ej,p]
        gain_q = slopes[ei,q]-slopes[ej,q]
        # Select strongest opposite responses, with a fallback for nonlinear effects.
        sign = np.where(gain_p>=0,1,-1)
        strength = np.minimum(abs(gain_p),-gain_q*sign)
        cap = np.minimum(np.minimum(free[ei],free[ej])*.8,.02)
        best = np.argsort(-(strength*cap),kind='stable')[:3]
        counts['screened'] += int(np.sum(strength>0))
        for at in best:
            recv,give = (ei[at],ej[at]) if sign[at]>0 else (ej[at],ei[at])
            for size in np.unique(np.minimum(cap[at],[1e-5,.001,.005,.02])):
                z = x[0].clone()*0
                z[recv],z[give] = size,-size
                tests.extend([x[0]+z,x[0]-z])
                wits.append((q,bp,int(recv),int(give),float(size)))
    hh, power = batch_heads(st,x,torch.stack(tests))
    best = {}
    flags = {}
    for j,(q,bp,recv,give,size) in enumerate(wits):
        hp,hm = hh[2*j:2*j+2]
        A = [(u-b)[users].min() for u in (hp,hm)]
        B = [(u-bp)[users].min() for u in (hp,hm)]
        other = users.copy()
        other[[p,q]]=False
        target = min(hp[p]-hm[p],hm[q]-hp[q])>1e-6
        system = target and min(A[0]-A[1],B[1]-B[0])>1e-6
        strict = system and A[0]>=-TOL and A[1]<-TOL and B[1]>=-TOL and B[0]<-TOL
        evidence = (int(strict),int(system),int(target),float(min(A[0]-A[1],B[1]-B[0])))
        if q not in best or evidence>best[q][0]:
            best[q]=(evidence,dict(q=q,recv=recv,give=give,size=size,bb=bp[[p,q]].tolist(),
                service=[*A,*B],target_diff=[float(hp[p]-hm[p]),float(hm[q]-hp[q])],
                other_min=[float((v-b)[other].min()) for v in (hp,hm)],
                power=[float(k) for k in power[2*j:2*j+2]],far=len(next(f for n,_,f in candidates if n==q))))
        flag=flags.setdefault(q,[False]*3)
        for k,v in enumerate((target,system,strict)):
            flag[k] |= bool(v)
    ans['pairs']=[dict(**best[q][1], flags=flags[q]) for q in best]
    return ans


def trace(m, st, obs, x, h):
    values={}
    def record(key):
        def hook(mod, args, out):
            values[key]=out.detach() if not isinstance(out,tuple) else tuple(y.detach() for y in out)
        return hook
    hooks=[]
    for idx, layer in enumerate(m.layers):
        # Nominal and fault layers call the same module; retain each invocation.
        def layer_hook(mod,args,out,j=idx):
            key=f'layer{j}'
            if key not in values:
                values[key]=tuple(y.detach() for y in out)
        hooks.append(layer.register_forward_hook(layer_hook))
    hooks.extend(mod.register_forward_hook(record(name)) for name,mod in
                 [('edge0',m.edge_nom),('node0',m.node_nom),('c',m.global_service),('h',m.memory)])
    try:
        bound=m.bind_graph(st.g,st.top)
        scores,_=bound(obs,st.top,h,st.co,x,x)
    finally:
        for hook in hooks:
            hook.remove()
    values.update(score=scores, shares=a.propose(x,scores,st.co))
    assert all('layer'+str(j) in values for j in range(2))
    return values


def response(g,x,h,m,phys):
    if not phys['pairs']:
        return []
    base=State(g)
    obs,_=base.observe(x)
    old=trace(m,base,obs,x,h)
    p=phys['p']
    result=[]
    for item in phys['pairs']:
        q=item['q']
        pair=[p,q]
        e1,e2=item['recv'],item['give']
        edges=[e1,e2]
        synthetic=replace(obs,node=obs.node.clone(),service_margin=obs.service_margin.clone())
        synthetic.node[:,pair,:2]=obs.node[:,pair[::-1],:2]
        synthetic.service_margin[:,pair]=obs.service_margin[:,pair[::-1]]
        bounds=g.effective_h_min().clone()
        bounds[:,pair]=bounds.new_tensor(item['bb'])
        live=State(replace(g,h_min_node=bounds))
        real,sol=live.observe(x)
        torch.testing.assert_close(real.service_margin,synthetic.service_margin,atol=1e-10,rtol=1e-9)
        torch.testing.assert_close(real.node[:,:,:4],synthetic.node[:,:,:4],atol=1e-10,rtol=1e-9)
        torch.testing.assert_close(real.edge,obs.edge,atol=1e-10,rtol=1e-9)
        z0=service_features(obs.service_margin,base.top.free)
        z1=service_features(real.service_margin,live.top.free)
        torch.testing.assert_close(z1,z0,atol=1e-10,rtol=1e-9)
        alternative=trace(m,live,real,x,h)
        feature=trace(m,base,synthetic,x,h)
        torch.testing.assert_close(alternative['score'],feature['score'],atol=1e-9,rtol=1e-8)
        def peak(a,b): return float((a-b).abs().max())
        dr=alternative['score']-old['score']
        def interior(ts):
            y=ts['shares'][0,edges]
            return bool(((y>base.co.lower[0,edges]+1e-10)&(y<base.co.upper[0,edges]-1e-10)).all())
        both=interior(old) and interior(alternative)
        ratio=float(((alternative['shares'][0,e1]/alternative['shares'][0,e2])/
                      (old['shares'][0,e1]/old['shares'][0,e2])).log())
        dlog=float(dr[0,e1]-dr[0,e2])
        if both:
            assert abs(ratio-dlog)<1e-8
        rec=dict(q=q,g=peak(z0,z1),c=peak(old['c'],alternative['c']),score=dlog,
                 target_node=peak(old['node0'][:,pair],alternative['node0'][:,pair]),
                 edge0=peak(old['edge0'][:,edges],alternative['edge0'][:,edges]),
                 hidden=peak(old['h'][edges],alternative['h'][edges]),interior=both,ratio=ratio,
                 local_action=float(dr.abs().max()),flags=item['flags'])
        original_bounds=g.effective_h_min()
        swapped_bounds=original_bounds.clone()
        swapped_bounds[:,pair]=original_bounds[:,pair[::-1]]
        mixed=State(replace(g,h_min_node=swapped_bounds))
        mixed_obs,_=mixed.observe(x)
        mixed_out=trace(m,mixed,mixed_obs,x,h)
        rec['threshold_swap_g']=peak(z0,service_features(mixed_obs.service_margin,mixed.top.free))
        mixed_d=mixed_out['score']-old['score']
        rec['threshold_swap_score']=float(mixed_d[0,e1]-mixed_d[0,e2])
        before=base.solve(old['shares'])['H'].amin(1)
        after=live.solve(alternative['shares'])['H'].amin(1)
        rec['new_target_benefit_m']=float((after-before)[0,q])
        rec['absolute_share_delta']=peak(old['shares'][:,edges],alternative['shares'][:,edges])
        rec['old_score_pair']=float(old['score'][0,e1]-old['score'][0,e2])
        rec['new_score_pair']=float(alternative['score'][0,e1]-alternative['score'][0,e2])
        rec['original_room_after_m']=float((before-original_bounds).masked_fill(~base.top.free,torch.inf).min())
        rec['swapped_room_after_m']=float((after-bounds).masked_fill(~base.top.free,torch.inf).min())
        for j in range(2):
            edge,node=old[f'layer{j}']
            edge2,node2=alternative[f'layer{j}']
            rec[f'node{j+1}']=peak(node[:,pair],node2[:,pair])
            rec[f'edge{j+1}']=peak(edge[:,edges],edge2[:,edges])
        result.append(rec)
    return result


@torch.no_grad()
def run(job):
    mode,i,s=job
    dest=Path(mode)/f'{i}_{s}.json'
    if dest.exists(): return
    if mode=='actions':
        seal=e.read(Path('control/physics_seal.json'))
        src=Path('physics')/dest.name
        assert seal[dest.name]==e.digest(src)
        saved=e.read(src)['data']
    data=[]
    with track_gga_calls() as count:
        for j,(row,state) in enumerate(snapshots(i,s)):
            if mode=='physics':
                row.update(hydraulic_pairs(*state))
            else:
                prior=saved[j]
                assert all(row[k]==prior[k] for k in row)
                row['responses']=response(*state,prior)
            data.append(row)
    write_result(dest,dict(data=data,calls=count.to_dict()))
    print(dest,flush=True)


if __name__=='__main__':
    setup()
    mode=sys.argv[1]
    if mode=='seal':
        files=[Path('physics')/f'{i}_{s}.json' for i,s in SHARDS]
        write_result(Path('control/physics_seal.json'),{p.name:e.digest(p) for p in files})
    elif len(sys.argv)>2:
        run((mode,int(sys.argv[2]),int(sys.argv[3])))
    else:
        with get_context('fork').Pool(12) as pool:
            pool.map(run,[(mode,i,s) for i,s in SHARDS],chunksize=1)

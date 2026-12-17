"""Read-only synthetic W1 / Global E24 trajectory, origin and one-action counterfactuals."""
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import torch

from train_global_service import model, u
from src.genfp_global_service import service_features
from src.hanoi_hydraulics import (WaterNetworkBatch, reduce_nominal_hydraulic_metrics,
                                  solve_hazen_williams, track_gga_calls)
from run_genfp_water_w1_independent import topology_keys

a, e, t = u.a, u.e, u.t
REF = Path('ref')
PANELS = ('independent', 'confirm', 'final', 'next')
INDEX = REF / 'GENFP_GLOBAL_CONVERGENCE_2026-12-12.json'
assert e.digest(INDEX) == 'b24cd58fcbee1557fc198ca5625356cd81aaf7a2324a149d51e3cc1a6296e94e'
STAMP = e.read(INDEX)
assert e.digest(REF/'locked.json') == STAMP['lock']
assert e.digest(REF/'fixed_train.json') == '660fcf54e2060169fb721896ee523565b12c69b90eac077248b948e3cf1089a5'


def policies(s):
    pair = (u.c.base('w1', s), model('global', s, 24))
    for name, m in zip(('w1', 'converged'), pair):
        assert a.sha256_tensors(m.state_dict()) == STAMP['weights'][name+str(s)]
        m.eval().requires_grad_(False)
    return pair


def shard(i):
    path = REF/f'eval/{i}.json'
    assert e.digest(path) == STAMP['files'][str(i)]
    row = e.read(path)
    root = Path(PANELS[i//20])
    assert e.digest(root/'seal.json') == row['seal'] and row['hashes'] == STAMP['weights']
    split, head, j = e.JOBS[i % 20]
    assert (split, head, j) == (row['split'], row['head'], row['j'])
    keys = e.read(root/'seal.json')[split]['keys'][j:j+8]
    batch = e.inputs(split, head, j, True, folder=root)
    return row, keys, batch


class State:
    def __init__(self, graph):
        self.g = graph
        self.top = a.prepare_topology(graph)
        self.co = a.ADAPTER.coordinates(graph)

    def solve(self, x):
        self.co.require_feasible(x)
        return solve_hazen_williams(self.co.to_native(x), self.g)

    def observe(self, x):
        sol = []
        obs = a.fields(self.g, self.co, self.top, x, sink=sol.append)
        return obs, sol[0]

    def stats(self, sol):
        g = self.g
        out = reduce_nominal_hydraulic_metrics(sol['H'], sol['Q'], sol['dH'], g,
            nom_head_weight=a.ADAPTER.nom_head_weight, smooth_tau=a.ADAPTER.smooth_tau)
        room = (sol['H'].amin(1)-g.effective_h_min()).masked_fill(~self.top.free, torch.inf).amin(1)
        return dict(obj=out['nom_obj'], power=sol['mean_diss_kw'], room=room)

    def source(self, sol):
        # Net injection (positive out of reservoir); separate actual backflow from empty-load flow.
        g = self.g
        low = g.effective_res_heads().masked_fill(~self.top.fixed, torch.inf).argmin(1)
        high = g.effective_res_heads().argmax(1)
        assert (self.top.fixed.sum(1) == 2).all() and (low != high).all()
        i, j = g.edge_index.unbind(1)

        def injection(n):
            sign = (i == n[:, None]).double() - (j == n[:, None]).double()
            return (sign[:, None] * sol['Q']).sum(-1)

        hi, lo = injection(high), injection(low)
        demand = g.demands.sum(-1)
        torch.testing.assert_close(hi+lo, demand, atol=2e-9, rtol=1e-9)
        return dict(low_in=(-lo).relu().mean(1), high_share=(hi/demand).mean(1))

    def empty(self, x, bound):
        empty = bound.empty
        assert empty.batch_size == self.g.batch_size
        sol = solve_hazen_williams(self.co.to_native(x), empty, call_tag='empty_load')
        high = self.g.effective_res_heads().argmax(1)
        i, j = self.g.edge_index.unbind(1)
        sign = (i == high[:, None]).double() - (j == high[:, None]).double()
        transfer = (sign[:, None]*sol['Q']).sum(-1).mean(1)
        assert (transfer >= -1e-9).all()
        return transfer


def vectors(m, obs, top):
    low = obs.service_margin.masked_fill(~top.free, torch.inf).amin(1)
    z = service_features(obs.service_margin, top.free)
    c = m.global_service.net(z.to(m.readout.weight))
    zz = z.clone()
    zz[:, 1] = 1.
    alt = m.global_service.net(zz.to(m.readout.weight))
    return dict(g=z, low=low, c=c, norm=c.norm(dim=1), critical_dc=(c-alt).norm(dim=1)), alt


def step(bound, state, obs, h, x, override=None):
    hook = None
    if override is not None:
        hook = bound.base.policy.global_service.register_forward_hook(lambda mod, args, out: override)
    try:
        score, new_h = bound(obs, state.top, h, state.co, x, x)
    finally:
        if hook is not None:
            hook.remove()
    return a.propose(x, score, state.co), new_h


def rows(d):
    values = {k: v.tolist() for k, v in d.items()}
    return [dict(zip(values, r)) for r in zip(*values.values(), strict=True)]


def append(records, label, data):
    for r, rec in zip(records, rows(data), strict=True):
        r.setdefault(label, []).append(rec)


def rollout(m, st, start, h, mode='base'):
    bound = m.bind_graph(st.g, st.top)
    logs = [{} for _ in start]
    x = start
    min_room = x.new_full((len(x),), torch.inf)
    for k in range(15):
        obs, sol = st.observe(x)
        override = None
        if k < 4 and hasattr(m, 'global_service'):
            ctx, alt = vectors(m, obs, st.top)
            if mode == 'base':
                append(logs, 'early', dict(**ctx, **st.stats(sol)))
            elif mode == 'flat':
                override = alt
            elif mode == 'off':
                override = torch.zeros_like(alt)
        if k:
            min_room = torch.minimum(min_room, st.stats(sol)['room'])
        x, h = step(bound, st, obs, h, x, override)
    final = st.stats(st.solve(x))
    final['path_room'] = torch.minimum(min_room, final['room'])
    return final, logs


def origin(batch, m, history):
    g, start = batch
    st = State(g)
    records = [dict() for _ in start]
    for actor, name in zip(m, ('w1', 'global')):
        h = a.prefix(actor, g, t.uniform_native_shares(st.co), start, st.co, st.top) if history else None
        for mode in (('base',) if name == 'w1' else ('base', 'flat', 'off')):
            end, logs = rollout(actor, st, start, h, mode)
            for rec, log, vals in zip(records, logs, rows(end), strict=True):
                rec.update(log)
                rec[name if mode == 'base' else mode] = vals
    return records


def training(j, s, m):
    ref = e.read(REF/'fixed_train.json')[f'converged{s}/24']
    normal = u.c.normal('train')[1]
    b = a.blocks('train')[1]
    challenge = WaterNetworkBatch(**b['graph'])
    keys1 = list(topology_keys(normal))
    keys2 = list(topology_keys(challenge))
    assert len(set(keys1) | set(keys2)) == 128 and keys2 == e.read(Path('frozen.json'))['train']['keys']
    ids = torch.arange(j, j+8)
    g, w = normal.slice(ids), challenge.slice(ids)
    x0, x = b['start'][ids], b['x'][ids]
    torch.testing.assert_close(t.uniform_native_shares(a.ADAPTER.coordinates(w)), x0)
    data = {}
    for key, graph, start, hist in (('nominal', g, t.uniform_native_shares(a.ADAPTER.coordinates(g)), False),
                                    ('matched', w, x0, False), ('cold', w, x, False), ('loose', w, x, True)):
        records = origin((graph, start), m, hist)
        for i, rec in enumerate(records):
            rec.update(seed=s, key=(keys1 if key == 'nominal' else keys2)[j+i], index=j+i)
            if key in ('nominal', 'loose'):
                assert abs(rec['global']['obj']/rec['w1']['obj'] - ref[key]['ratios'][j+i]) < 1e-7
        data[key] = records
    return data


def metadata(i, s, raw, keys):
    return [dict(shard=i, key=k, seed=s, index=raw['j']+j, panel=PANELS[i//20],
                 size=raw['split'], head=raw['head']) for j, k in enumerate(keys)]


def path(i, s, m):
    raw, keys, batch = shard(i)
    _, g, _, start, _ = batch['nominal']
    assert raw['head'] == 1 and list(topology_keys(g)) == keys
    records = metadata(i, s, raw, keys)
    st = State(g)
    for mode in ('flat', 'off'):
        end, _ = rollout(m[1], st, start, None, mode)
        for rec, d in zip(records, rows(end), strict=True):
            rec[mode] = d
    for owner, label in enumerate(('w1', 'global')):
        replay(m, st, start, owner, records, label)
        archive = raw['outputs']['nominal'][('w1', 'converged')[owner]+str(s)]
        for rec, old in zip(records, archive, strict=True):
            end = rec[label]['base'][-1]
            assert abs(end['obj']/old['obj']-1.) < 1e-8 and end['room'] >= -1e-4
    for rec in records:
        for label, other in [('w1', 'global'), ('global', 'w1')]:
            assert abs(rec[label]['takeover'][0]['obj']/rec[other]['base'][-1]['obj']-1) < 1e-5
    return records


def rerun(st, actor, seq):
    # At step k add the new post-action fork to the k already evolving forks.
    b = st.g.batch_size
    x = h = None
    for k, (new_x, new_h) in enumerate(seq):
        if k:
            obs, _ = live.observe(x)
            x, h = step(bound, live, obs, h, x)
            x, h = torch.cat((x, new_x)), torch.cat((h, new_h))
        else:
            x, h = new_x, new_h
        live = State(st.g.slice(torch.arange(b).repeat(len(x)//b)))
        bound = actor.bind_graph(live.g, live.top)
    end = live.stats(live.solve(x))
    return [{k: v[i:i+b] for k,v in end.items()} for i in range(0, len(x), b)]


def replay(m, st, start, owner, records, label):
    home, guest = m[owner], m[1-owner]
    own, alt = [actor.bind_graph(st.g, st.top) for actor in (home, guest)]
    h = z = None
    x = start
    branches, exchanges = [], []
    out = [dict() for _ in records]
    for k in range(16):
        obs, sol = st.observe(x)
        append(out, 'base', dict(**st.stats(sol), **st.source(sol), empty=st.empty(x, own), x=x))
        if k == 15:
            break
        if k < 4:
            append(out, 'early', vectors(m[1], obs, st.top)[0])
        y, h = step(own, st, obs, h, x)
        v, z = step(alt, st, obs, z, x)
        branches.append((v, z))
        my, mv = a.tv(x, y), a.tv(x, v)
        mass = torch.minimum(my, mv)
        py = x + (y-x)*(mass/my.clamp_min(1e-30))[:, None]
        pv = x + (v-x)*(mass/mv.clamp_min(1e-30))[:, None]
        for state in (py, pv):
            torch.testing.assert_close(a.tv(x,state), mass, atol=1e-12, rtol=1e-10)
        exchanges.append((torch.cat((py,pv)), torch.cat((h,h))))
        delta, other = y-x, v-x
        append(out, 'actions', dict(tv=my, other_tv=mv, mass=mass,
               take=delta.argmax(1), give=delta.argmin(1),
               other_take=other.argmax(1), other_give=other.argmin(1),
               other_delta=other, cos=torch.nn.functional.cosine_similarity(delta,other,dim=1),
               unmatched=a.tv(py,pv)/mass.clamp_min(1e-30)))
        for key, state in [('alt',v), ('match',py), ('swap',pv)]:
            sol = st.solve(state)
            append(out, key, dict(**st.stats(sol), **st.source(sol), empty=st.empty(state,own)))
        x = y
    for d in rerun(st, guest, branches):
        append(out, 'takeover', d)
    append(out, 'takeover', st.stats(st.solve(x)))
    ends = rerun(st, home, exchanges)
    for d,w in zip(ends[::2], ends[1::2], strict=True):
        append(out, 'match_final', d)
        append(out, 'swap_final', w)
    for rec, r in zip(records, out, strict=True):
        rec[label] = r
        for name in ('match', 'swap'):
            assert abs(r[name][-1]['obj']/r[name+'_final'][-1]['obj']-1.) < 1e-7


def write_result(dest, d):
    temp = dest.with_suffix('.part')
    temp.write_text(json.dumps(d, allow_nan=False))
    temp.replace(dest)


@torch.no_grad()
def job(args):
    label, i, s = args
    dest = Path(label)/f'{i}_{s}.json'
    if dest.exists():
        return
    start = time.monotonic()
    m = policies(s)
    with track_gga_calls() as calls:
        data = (training if label == 'train_start' else path)(i, s, m)
    assert not calls.n1_calls
    write_result(dest, dict(seconds=time.monotonic()-start, calls=calls.to_dict(), data=data))
    print('saved', dest, round(time.monotonic()-start, 2), flush=True)


def setup():
    torch.set_num_threads(1)
    a.enable_strict_determinism(0)


if __name__ == '__main__':
    setup()
    if sys.argv[1] == 'smoke':
        job(('train_start', 0, 0))
        job(('paths', 79, 0))
    else:
        jobs = [('train_start', j, s) for j in range(0,64,8) for s in range(2)]
        jobs += [('paths', i, s) for i in reversed(range(80)) if i%20 in (13,14,15,18,19) for s in range(2)]
        with get_context('fork').Pool(12) as pool:
            pool.map(job, jobs, chunksize=1)

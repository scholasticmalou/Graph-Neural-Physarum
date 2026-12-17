"""Recompute A1-v3 tables using only logged states. No policy or GGA calls."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median
import sys

import networkx as nx

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT.parent/'bioai_a1v2_20261213_oqrzGe'))
import summarize_genfp_water_a1_v2 as ref

PREFIX = 'GENFP_WATER_A1_V3_2026-12-13'
REF_HASH = 'baa4e1f498fa9ec63d7acc277233093006327b2bc63842fbffe0740cfd84f1bb'
EPS = 1e-10


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def paths(case, run, node_ids):
    """Freeze today's incoming-flow fractions. Decompose the next head change along that DAG."""
    nodes = case['network']['nodes']
    ids = [n['node_id'] for n in nodes]
    fixed = {n['index'] for n in nodes if n['reservoir']}
    edges = case['network']['edges']
    path = run['path']
    exponent = -4.8704/case['adapter']['gamma']
    for t, (p, q) in enumerate(zip(path[:-1], path[1:], strict=True)):
        h, hh = p['head'], q['head']
        x, y = p['material'], q['material']
        incoming = defaultdict(list)
        net, net1 = defaultdict(float), defaultdict(float)
        for e, (a, b) in enumerate(edges):
            f = p['flow'][e]
            net[a] += f
            net[b] -= f
            net1[a] += q['flow'][e]
            net1[b] -= q['flow'][e]
            u, v = (a, b) if f > 0 else (b, a)
            if f and h[u] > h[v]:
                incoming[v].append((abs(f), u, e))
        order = sorted(range(len(nodes)), key=h.__getitem__)
        for label in node_ids:
            i = ids.index(label)
            frac = defaultdict(float)
            frac[i] = 1.
            used = {}
            for v in order:
                if v in fixed or not frac[v]:
                    continue
                total = math.fsum(f for f, _, _ in incoming[v])
                assert total > 0
                for f, u, e in incoming[v]:
                    w = frac[v]*f/total
                    frac[u] += w
                    used[e] = (w,u,v)
            assert abs(sum(frac[j] for j in fixed)-1) < EPS
            r = max(fixed,key=frac.__getitem__)
            c = z = cap_c = cap_z = cap_length = length = 0.
            for e, (w, u, v) in used.items():
                drop = h[u]-h[v]
                dc = drop*math.expm1(exponent*math.log(y[e]/x[e]))
                dz = (hh[u]-hh[v])-drop-dc
                c += w*dc
                z += w*dz
                length += w
                if x[e] >= case['upper'][e]-EPS:
                    cap_length += w
                    cap_c += w*dc
                    cap_z += w*dz
            assert abs(h[i]-hh[i]-c-z) < 1e-8
            f, u, e = max(incoming[i])
            n = nodes[i]
            yield dict(city=case['city'], method=run['method'], seed=run['seed'], node_id=label, t=t,
                       margin=h[i]-n['required_m'], next_margin=hh[i]-n['required_m'],
                       gate=p.get('shared',{}).get('gate'), main_source=ids[r], share=frac[r],
                       injection_lps=net[r]*1000, injection_change_lps=(net1[r]-net[r])*1000,
                       expected_pipes=length, upper_fraction=cap_length/length,
                       C_m=c, Z_m=z, upper_C_m=cap_c, upper_Z_m=cap_z,
                       upstream=ids[u], pipe_index=e, flow_lps=f*1000,
                       pipe_share_pct=100*x[e], next_share_pct=100*y[e],
                       pipe_cap_pct=100*case['upper'][e], at_cap=x[e]>=case['upper'][e]-EPS,
                       pipe_drop_m=h[u]-h[i], next_pipe_drop_m=hh[u]-hh[i],
                       upstream_head_change_m=hh[u]-h[u])


def main():
    lock = digest(ROOT/'sealed.json')
    seal = ref.read(ROOT/'sealed.json')
    assert seal['history'] == REF_HASH
    result = dict(inputs=lock, history=REF_HASH, cities={}, balerma_timing={}, tolerance=ref.TOL)
    endpoints, curves, residuals, history, supply = [], [], [], [], []
    for city in ref.CITIES:
        case = ref.read(ROOT/'out'/f'{city}_cpu.json')
        assert case['city'] == city and case['device'] == 'cpu' and case['inputs'] == lock
        assert case['adapter']['lambda_fail'] == 0 and len(case['history']) == 12
        assert [(r['method'],r['seed']) for r in case['runs']] == [(m,s) for m in ('S','O') for s in (0,1)]
        g = nx.Graph(case['network']['edges'])
        nodes = case['network']['nodes']
        assert nx.is_connected(g) and len(g) == len(nodes)
        for run in case['runs']:
            start = len(residuals)
            row = ref.summarize_run(case, run, g, curves, residuals)
            endpoints.append(row)
            path = run['path']
            for k in ('material','head','total','g'):
                assert path[0][k] == case['history'][0]['path'][0][k]
            for p, cr in zip(path, curves[-16:], strict=True):
                assert len(p['flow']) == len(p['material']) == len(case['upper'])
                assert all(lo-EPS <= v <= hi+EPS for lo,v,hi in
                           zip(case['lower'],p['material'],case['upper'],strict=True))
                assert ('broadcast' in p) == (p['t'] < 15)
                assert ('shared' in p) == (run['method']=='S' and p['t']<15)
                cr['broadcast_used'] = 'broadcast' in p
                cr['c_norm'] = math.hypot(*p['broadcast']) if 'broadcast' in p else None
                for k in ('alpha','last','gate','rho'):
                    cr[k] = p.get('shared',{}).get(k)
                if cr['gate'] is not None:
                    assert 0 <= cr['gate'] <= 1 and (not p['nodes_below'] or cr['gate']==1.)
                    assert abs(cr['gate']-cr['alpha']-(1-cr['alpha'])*cr['rho']*cr['last']) < EPS
            late = {n['node_id'] for n in nodes if not n['reservoir'] and any(
                n['required_m']-p['head'][n['index']] > ref.TOL for p in path[5:])}
            supply.extend(paths(case, run, sorted(late)))
            for node in residuals[start:]:
                ok = [node[f'deficit_signed_T{t}'] <= ref.TOL for t in range(16)]
                node['first_served'] = next((t for t,v in enumerate(ok) if v),None)
                node['last_served'] = max((t for t,v in enumerate(ok) if v),default=None)
                node['relapses'] = sum(a and not b for a,b in zip(ok,ok[1:]))
            row['never_served_users'] = sum(n['first_served'] is None for n in residuals[start:])
            row['relapsed_users'] = row['nodes_below']-row['never_served_users']
            row['last_gate'] = curves[-2]['gate']
        history.extend(ref.endpoint(city, r) for r in case['history'])
        methods = {}
        for m in ('S','O','W1','M','E24','unit','fixed','np','fsnet'):
            rows = [z for z in endpoints+history if z['city']==city and z['method']==m]
            assert len(rows) == (1 if m in ('unit','fixed') else 2)
            viable = [v['objective'] for v in rows if v['served']]
            methods[m] = dict(service=len(viable), n=len(rows), ever=sum(v['first_service'] is not None for v in rows),
                              mean_served=fmean(viable) if viable else None, details=rows)
        result['cities'][city] = dict(methods=methods, pipes=len(case['upper']), nodes=len(nodes),
                                      budget=case['budget'], adapter=case['adapter'])
        print(city, [(m, methods[m]['service'],methods[m]['mean_served']) for m in ('S','O')])
    for device in ('cpu','cuda'):
        case = ref.read(ROOT/'out'/f'balerma_{device}.json')
        assert case['inputs']==lock and case['device']==device
        stats = {}
        for m in ('S','O'):
            timings = [r['timing'] for r in case['runs'] if r['method']==m]
            assert len(timings)==2
            for t in timings:
                assert t['calls_per_run']['total_calls']==30 and t['first']['calls_per_run']['total_calls']==2
                assert len(t['ms'])==len(t['first']['ms'])==5
            stats[m] = dict(pooled_first_ms=median(v for t in timings for v in t['first']['ms']),
                            pooled_T15_ms=median(v for t in timings for v in t['ms']), seeds=timings)
        result['balerma_timing'][device] = stats
        print(device, case['hardware'],[(m,v['pooled_first_ms'],v['pooled_T15_ms']) for m,v in stats.items()])
    result['calls'] = {k:sum(r[k] for r in endpoints) for k in
                       ('gga','nominal_gga','empty_gga','n1_gga','offline_gga')}
    assert result['calls']==dict(gga=480,nominal_gga=300,empty_gga=180,n1_gga=0,offline_gga=320)
    assert len(endpoints)==20 and len(history)==60 and len(curves)==320
    assert len(residuals)==sum(r['nodes_below'] for r in endpoints)
    assert sum(r['broadcast_used'] for r in curves)==300 and sum(r['gate'] is not None for r in curves)==150
    ref.PREFIX = str(ROOT/PREFIX)
    for key, rows in [('ENDPOINTS', endpoints), ('TRAJECTORIES', curves), ('NODES', residuals),
                      ('SUPPLY', supply), ('HISTORY', history)]:
        ref.write_table(key, rows)
        print(key, len(rows))
    (ROOT/(PREFIX+'.json')).write_text(json.dumps(result, indent=2,allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()

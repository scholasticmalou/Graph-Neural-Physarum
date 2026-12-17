"""Verify the frozen A1-v2 logs and export endpoints, trajectories and pressure maps."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median

import networkx as nx


PREFIX = 'GENFP_WATER_A1_V2_2026-12-13'
CITIES = ('balerma', 'zhijiang', 'modena', 'pescara', 'hanoi')
POLICIES = ('W1', 'M', 'E24')
TOL = 1e-4
G_NAMES = ('g_min', 'g_critical', 'g_average', 'g_stress')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_table(name, rows):
    with Path(f'{PREFIX}_{name}.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def movement(a, b):
    return 50 * math.fsum(abs(x-y) for x, y in zip(a['material'], b['material'], strict=True))


def rises(path, key):
    up = []
    for prev, now in zip(path[1:-1], path[2:], strict=True):
        x, y = prev[key], now[key]
        if y-x > 1e-10 * max(1, abs(x), abs(y)):
            up.append(str(now['t']))
    return ' '.join(up)


def endpoint(city, run):
    path = run['path']
    start, end = path[0], path[-1]
    viable = [p for p in path if p['service']]
    first = viable[0]['t'] if viable else None
    best = min(viable, key=lambda p: p['total'], default=None)
    low = min(path, key=lambda p: p['nom_max_deficit'])
    assert (first, best and best['t'], low['t']) == (run['first_service'], run['best_service'], run['least_deficit'])
    assert end['t'] == run['last_step'] == len(path)-1
    assert run['calls']['n1_calls'] == run['offline_gga']['n1_calls'] == 0
    assert run['offline_gga']['total_calls'] == len(path)
    for t, p in enumerate(path):
        assert p['t'] == t and p['service'] == (p['nom_max_deficit'] <= TOL)
        assert abs(math.fsum(p['material'])-1) < 1e-10 and p['nom_obj'] == p['total']
    lost = [p['t'] for p in path if first is not None and p['t'] > first and not p['service']]
    return dict(city=city, method=run['method'], seed=run['seed'], delivery_step=end['t'],
                served=end['service'], objective=end['total'], diss_kw=end['nom_diss_kw'],
                deficit_m=end['nom_max_deficit'], initial_deficit_m=start['nom_max_deficit'],
                first_service=first, best_step=best and best['t'], best_objective=best and best['total'],
                best_diss_kw=best and best['nom_diss_kw'], least_step=low['t'],
                least_deficit_m=low['nom_max_deficit'], rebound_pct=run['rebound_pct'],
                first_relapse=lost[0] if lost else None, gga=run['calls']['total_calls'],
                offline_gga=run['offline_gga']['total_calls'])


def inspect_state(state, nodes, weight):
    margins = {i: state['head'][i]-nd['required_m'] for i, nd in enumerate(nodes) if not nd['reservoir']}
    worst = min(margins, key=margins.get)
    below = {i for i, v in margins.items() if v < -TOL}
    assert len(below) == state['nodes_below'] and margins[worst] == state['min_margin_m']
    assert state['nom_max_deficit'] == max(0., -margins[worst])
    assert math.isclose(state['total'], state['nom_diss_kw'] + weight * state['nom_head_pen'], rel_tol=1e-12)
    # Independent scalar reconstruction from the archived user heads, including near-zero margins.
    x = [v/state['scale_m'] for v in margins.values()]
    lo, avg = min(x), fmean(x)
    g = (lo/math.hypot(lo, 1.), lo/math.hypot(lo, .02), avg/math.hypot(avg, .1),
         fmean(1/(1+math.exp(min(v/.02, 700))) for v in x))
    assert max(abs(a-b) for a, b in zip(g, state['g'], strict=True)) < 1e-12
    return worst, below


def summarize_run(case, run, graph, curves, residuals):
    row = endpoint(case['city'], run)
    tag = {k: row[k] for k in ('city', 'method', 'seed')}
    path, calls, timing = run['path'], run['calls'], run['timing']
    nodes = case['network']['nodes']
    assert len(path) == 16 and calls['nominal_calls'] == 15
    assert calls == timing['calls_per_run'] and len(timing['ms']) == 5
    assert calls['total_calls'] == 15 + calls['other_calls'] == calls['total_batch_scenarios']
    assert calls['other_calls'] == (0 if case['city'] in ('zhijiang', 'hanoi') else 15)
    assert median(timing['ms']) == timing['median_ms']
    total, worst_ids = 0., []
    for t, p in enumerate(path):
        assert ('c' in p) == (t < 15 and run['method'] == 'E24')
        assert len(p['material']) == len(case['network']['edges'])
        worst, below = inspect_state(p, nodes, case['adapter']['nom_head_weight'])
        worst_ids.append(worst)
        step = movement(path[t-1], p) if t else 0.
        total += step
        curves.append(dict(**tag, t=t, service=p['service'], objective=p['total'], diss_kw=p['nom_diss_kw'],
                           penalty=p['total']-p['nom_diss_kw'], deficit_m=p['nom_max_deficit'],
                           min_margin_m=p['min_margin_m'], min_pressure_m=p['nom_min_pressure'],
                           tightest_id=nodes[worst]['node_id'], nodes_below=p['nodes_below'],
                           step_pct=step, cumulative_pct=total, net_pct=movement(path[0], p),
                           scale_m=p['scale_m'], **dict(zip(G_NAMES, p['g'])), broadcast_used='c' in p,
                           c_norm=math.hypot(*p['c']) if 'c' in p else None, audit_gga_ms=p['solve_ms']))
    end = path[-1]
    components = sorted(nx.connected_components(graph.subgraph(below)), key=lambda c: (-len(c), min(c)))
    for i in sorted(below, key=lambda i: end['head'][i]-nodes[i]['required_m']):
        n = nodes[i]
        x, y = n['xy'] or (None, None)
        cid = next(j for j, group in enumerate(components) if i in group)
        gaps = [n['required_m']-p['head'][i] for p in path]
        residuals.append(dict(**tag, node_id=n['node_id'], deficit_m=gaps[-1], head_m=end['head'][i],
                              required_m=n['required_m'], elevation_m=n['elevation_m'], demand_lps=n['demand_lps'],
                              x=x, y=y, nearest_source=' '.join(n['nearest']), hops=n['hops'], degree=n['degree'],
                              neighbors=' '.join(nodes[k]['node_id'] for k in graph[i]),
                              cluster=cid+1, cluster_size=len(components[cid]),
                              below_T1_T15=sum(v > TOL for v in gaps[1:]), tightest_T1_T15=worst_ids[1:].count(i),
                              **{f'deficit_signed_T{t}': v for t, v in enumerate(gaps)}))
    row.update(nodes_below=len(below), clusters=len(components), min_margin_m=end['min_margin_m'],
               tightest_id=nodes[worst]['node_id'], tightest_hops=nodes[worst]['hops'],
               cumulative_pct=total, net_pct=movement(path[0], end),
               nominal_gga=calls['nominal_calls'], empty_gga=calls['other_calls'], n1_gga=calls['n1_calls'],
               newton_iters=calls['total_newton_iters'], cpu_ms=timing['median_ms'],
               first_cpu_ms=timing.get('first', {}).get('median_ms'), audit_ms=run['offline_ms'],
               **dict(zip(G_NAMES, end['g'])))
    assert row['net_pct'] <= total + 1e-10
    for name, key in [('objective','total'), ('diss','nom_diss_kw'), ('deficit','nom_max_deficit')]:
        steps = rises(path, key)
        row[name+'_nonincreasing'] = not steps
        row[name+'_increases'] = len(steps.split())
        row[name+'_up_steps'] = steps
    return row


def main():
    lock = hashlib.sha256(Path('sealed.json').read_bytes()).hexdigest()
    assert lock == 'baa4e1f498fa9ec63d7acc277233093006327b2bc63842fbffe0740cfd84f1bb'
    summary = dict(input_sha256=lock, tolerance_m=TOL, cities={}, balerma_timing={})
    endpoints, curves, residuals, history, errors = [], [], [], [], []
    for city in CITIES:
        case = read(f'out/{city}_cpu.json')
        assert case['city'] == city and case['inputs'] == lock and case['adapter']['lambda_fail'] == 0
        assert [(r['method'],r['seed']) for r in case['runs']] == [(m,s) for m in POLICIES for s in (0,1)]
        assert sorted(r['method'] for r in case['history']) == ['fixed','fsnet','fsnet','np','np','unit']
        graph = nx.Graph(case['network']['edges'])
        nodes = case['network']['nodes']
        assert len(nodes) == len(graph) and nx.is_connected(graph)
        start = case['runs'][0]['path'][0]
        for r in case['runs']:
            for k in ('material','head','total','g'):
                assert r['path'][0][k] == start[k]
            if r['method'] == 'W1':
                errors.append(r['a1_max_abs'])
            endpoints.append(summarize_run(case, r, graph, curves, residuals))
        history.extend(endpoint(city, r) for r in case['history'])
        city_rows = [row for row in endpoints+history if row['city']==city]
        methods = {}
        for m in (*POLICIES,'unit','fixed','fsnet','np'):
            rows = [r for r in city_rows if r['method']==m]
            viable = [r['objective'] for r in rows if r['served']]
            methods[m] = dict(n=len(rows), service=len(viable), ever=sum(r['best_step'] is not None for r in rows),
                              mean_served=fmean(viable) if viable else None, details=rows)
        summary['cities'][city] = dict(methods=methods, pipes=len(case['network']['edges']), nodes=len(nodes),
                                      users=sum(not n['reservoir'] for n in nodes), budget=case['budget'],
                                      adapter=case['adapter'], scale_m=start['scale_m'])
        print(city, [(m, row['service'],row['mean_served']) for m, row in methods.items()])
    for device in ('cpu', 'cuda'):
        case = read(f'out/balerma_{device}.json')
        assert case['inputs'] == lock and case['device']==device
        stats = {}
        for m in POLICIES:
            timings = [r['timing'] for r in case['runs'] if r['method']==m]
            assert len(timings)==2
            for t in timings:
                assert t['calls_per_run']['total_calls'] == 30 and t['first']['calls_per_run']['total_calls']==2
                assert len(t['ms']) == len(t['first']['ms']) == 5
            stats[m] = dict(pooled_first_ms=median(v for t in timings for v in t['first']['ms']),
                            pooled_T15_ms=median(v for t in timings for v in t['ms']), seeds=timings)
        summary['balerma_timing'][device] = stats
        print(device, [(m,s['pooled_first_ms'],s['pooled_T15_ms']) for m,s in stats.items()])
    assert len(endpoints) == len(history) == 30 and len(curves) == 480 and len(errors)==10
    assert len(residuals) == sum(r['nodes_below'] for r in endpoints)
    assert sum(r['broadcast_used'] for r in curves)==150
    summary['W1_max_abs'] = {k:max(e[k] for e in errors) for k in errors[0]}
    summary['calls'] = {k:sum(r[k] for r in endpoints) for k in ('gga','nominal_gga','empty_gga','n1_gga','offline_gga')}
    assert summary['calls']['gga'] == 720 and summary['calls']['offline_gga'] == 480
    for name, rows in [('ENDPOINTS',endpoints), ('TRAJECTORIES',curves), ('NODES',residuals), ('A1_REFERENCES',history)]:
        write_table(name, rows)
        print(name,len(rows))
    print(summary['W1_max_abs'],summary['calls'])
    Path(PREFIX+'.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()

"""Read-only cross-check of paired E12/E24 synthetic handoffs from the sealed archive."""
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean, median
import tarfile


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'archive/water_global_service/GLOBAL_CONVERGENCE.tar.gz'
PANELS = ('independent', 'confirm', 'final', 'next')
ARMS = ('pair', 'global', 'converged')


def pct(log_ratio):
    return 100 * math.expm1(log_ratio)


def delivery(rows):
    counts = {arm: sum(r[arm] for r in rows) for arm in ARMS}
    return dict(n=len(rows), **counts,
                e24_gain=sum(r['converged'] and not r['global'] for r in rows),
                e24_loss=sum(r['global'] and not r['converged'] for r in rows))


def tail(rows):
    # Average seed log ratios on each topology before ranking. No rows are removed.
    grouped = defaultdict(dict)
    for r in rows:
        grouped[r['panel'], r['size'], r['index']][r['seed']] = r['log_cost']
    assert all(set(v) == {0, 1} for v in grouped.values())
    ranked = sorted(((fmean(v.values()), k) for k, v in grouped.items()), reverse=True)
    positive = sum(max(0., x) for x, _ in ranked)

    def moves(sample):
        return dict(n=len(sample), first_lower=sum(r['first_tv'] < 1 for r in sample),
                    **{k: median(r[k] for r in sample) for k in ('first_tv', 'total_tv', 'net')})

    return dict(topologies=len(grouped), cost_pct=pct(fmean(x for x, _ in ranked)),
                topology_median_pct=median(pct(x) for x, _ in ranked),
                top3_positive_log_share=sum(max(0., x) for x, _ in ranked[:3]) / positive,
                top3=[dict(case=k, gap_pct=pct(x), by_seed_pct=[pct(grouped[k][s]) for s in (0, 1)])
                      for x, k in ranked[:3]], moves=moves(rows),
                above=moves([r for r in rows if r['log_cost'] > math.log(1.02)]),
                within=moves([r for r in rows if r['log_cost'] <= math.log(1.02)]))


def boundary(r, ok24):
    item = dict(key=r['key'], panel=r['panel'], size=r['size'], seed=r['seed'], head=r['head'],
                pair=r['pair_ok'], global_ok=r['ok'], converged=ok24, first=r['first'])
    if r['cut'] >= 0:
        lag = r['cut'] + 1 - r['first']
        nearer = r['dc'] > r['dist_loose']
        step = r['step']
        item.update(lag=lag, breach=r['cut']+1, room=r['room'], g=r['history'][-1]['g'],
                    dc=r['dc'], dist_loose=r['dist_loose'], closer_loose=nearer,
                    immediate_loose_critical=lag == 1 and nearer and step['critical']['ok'],
                    hold=step['hold']['ok'], critical=step['critical']['ok'], half=step['half']['ok'],
                    from_first=r['end']['from_first']['ok'], hold_to_end=r['end']['hold_to_end']['ok'])
    return item


def audit():
    digest = sha256(ARCHIVE.read_bytes()).hexdigest()
    assert digest == '862f7549dfc34a8cae29cd8e8b0fd7d1b8014d72e49c3f6c48774f3c22a3b1b2'
    wide, nominal, events, joint = [], [], [], defaultdict(list)
    with tarfile.open(ARCHIVE) as archive:
        def read(name):
            return archive.extractfile(name).read()

        summary = json.loads(read('GENFP_GLOBAL_CONVERGENCE_2026-12-12.json'))
        inputs = {f: h for h, f in (line.split(maxsplit=1) for line in read('input.sha256').decode().splitlines())}
        for i in range(80):
            source = read(f'eval/{i}.json')
            assert sha256(source).hexdigest() == summary['files'][str(i)]
            batch = json.loads(source)
            assert batch['shard'] == i and batch['hashes'] == summary['weights']
            o, size = batch['outputs'], batch['split']
            if 'wide' in o:
                name = f'diag/{i}.json'
                data = read(name)
                assert sha256(data).hexdigest() == inputs[name]
                for r in json.loads(data):
                    s, j = str(r['seed']), r['index']
                    assert (r['shard'], r['size'], r['head']) == (i, size, batch['head'])
                    ok = {arm: o['wide'][arm+s][j]['ok'] for arm in ARMS}
                    assert r['ok'] == ok['global'] and r['pair_ok'] == ok['pair']
                    assert r['actual_path'] == o['wide']['global'+s][j]['path']
                    wide.append(dict(seed=r['seed'], **ok))
                    events.append(boundary(r, ok['converged']))
                    if i >= 60 and r['head'] == 1:
                        ref = o['loose']['w1'+s][j]['obj']
                        joint[size].append({arm: ok[arm] and o['loose'][arm+s][j]['ok'] and
                                            o['loose'][arm+s][j]['obj'] <= 1.02 * ref for arm in ARMS})
            elif batch['head'] == 1:
                for s in (0, 1):
                    ref, cur = (o['nominal'][arm+str(s)] for arm in ('w1', 'converged'))
                    for j, (a, b) in enumerate(zip(cur, ref, strict=True)):
                        assert a['ok'] and b['ok']
                        nominal.append(dict(panel=PANELS[i//20], size=size, index=batch['j']+j, seed=s,
                                            log_cost=math.log(a['obj']/b['obj']),
                                            **{k: a[k]/b[k] for k in ('first_tv', 'total_tv', 'net')}))
    assert len(wide) == len({(r['key'], r['head'], r['seed']) for r in events}) == 640
    assert len(nominal) == 320 and len(joint['id']) == 48 and len(joint['ood']) == 32
    assert delivery(wide)['converged'] == summary['pooled']['wide']['ok']['new']
    for arm in ARMS:
        assert sum(x[arm] for block in joint.values() for x in block) == summary['joint']['wide/head1'][arm]['joint']
    cells = {'all': tail(nominal)}
    for panel in PANELS:
        for size in ('id', 'ood'):
            key = f'{panel}/nominal/{size}_1'
            cells[key] = tail([r for r in nominal if r['panel'] == panel and r['size'] == 'normal_'+size])
            assert math.isclose(cells[key]['cost_pct'], summary['groups'][key]['converged']['cost_all'])
    relost = [r for r in events if not r['global_ok'] and r['first'] is not None]
    assert len(relost) == summary['pooled']['wide']['relost']['old']
    return dict(source=digest, by_seed=[delivery([x for x in wide if x['seed'] == k]) for k in (0, 1)],
                seed0_losses=[r for r in events if r['pair'] and not r['global_ok'] and r['seed'] == 0],
                immediate_loose_critical=sum(r['immediate_loose_critical'] for r in relost),
                joint={k: delivery(rows) for k, rows in joint.items()}, nominal_h1=cells)


if __name__ == '__main__':
    out = ROOT / 'results/GENFP_GLOBAL_DELIVERY_2026-12-12.json'
    out.write_text(json.dumps(audit(), indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(out)

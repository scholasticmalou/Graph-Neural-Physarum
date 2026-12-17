"""Read-only post-hoc checks of the archived scores; no model loading."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import tarfile


def pressure(rows, arm):
    def path(k, end):
        return mean(sum(r['out'][k]['path'][1:end+1]) for r in rows)

    def extra(end):
        return path('c'+arm, end) - path(arm, end)

    def movement(k):
        return mean(r['out'][k]['first_tv'] for r in rows)

    print('extra gap sums T1/3/15', [round(extra(t), 4) for t in (1, 3, 15)],
          'first movement W1/old/new', [round(movement(k), 5) for k in ('w1', arm, 'c'+arm)],
          'full strength', sum(r['out']['c'+arm]['first_cap']['l'] == 1 for r in rows))


def preference(rows, arm):
    old = [r['outputs'][arm]['score'] for r in rows]
    seq = [r['outputs']['c'+arm] for r in rows]
    new = [v['score'] for v in seq]
    # Recombine summary coordinates, not actions or hydraulic trajectories.
    counts = [[sum(r['r'] > abs(b['b']) + 1e-8 for r, b in zip(x, y, strict=True))
               for y in (old, new)] for x in (old, new)]
    print('r x b', counts, 'median |b|, |r| old/new',
          [[round(median(abs(v[k]) for v in group), 6) for k in ('b', 'r')]
           for group in (old, new)], 'base', round(median(abs(v['base']['b']) for v in seq), 6),
          'reduced', sum(abs(v['score']['b']) < abs(v['base']['b']) for v in seq))


def main():
    root = Path(__file__).resolve().parents[1]
    index = json.loads((root/'results/GENFP_CONDITIONAL_SERVICE_2026-12-13.json').read_bytes())
    with tarfile.open(root/'archive/water_global_service/CONDITIONAL_2026-12-13.tar.gz') as f:
        def read(name):
            return f.extractfile(name).read()

        for path in ('experiments/train_conditional_helpers.py', 'src/genfp_conditional.py'):
            assert read(path).replace(b'\r\n', b'\n') == (root/path).read_bytes().replace(b'\r\n', b'\n')
        for section, folder in [('delivery', 'scores'), ('swaps', 'swaps')]:
            groups = {'prior4': [], 'holdout': []}
            files = index[section]['files']
            for name in sorted(files, key=lambda n: f.getmember(folder+'/'+n).offset):
                content = read(folder+'/'+name)
                assert sha256(content).hexdigest() == files[name]
                d = json.loads(content)
                assert index['lock'] == d['lock']
                if name.startswith('edge'):
                    continue
                if section == 'delivery':
                    for r in d['rows']:
                        groups['holdout' if r['tag'] == 'holdout' else 'prior4'].append(r)
                else:
                    key = 'holdout' if int(name.split('_')[0]) >= 80 else 'prior4'
                    groups[key].extend(r for r in d['rows'] if r['outputs']['control']['inner'])
            for tag, rows in groups.items():
                for arm in ('up', 'both'):
                    if section == 'delivery':
                        for task in ('tight', 'wide'):
                            print(tag, arm, task, end=' ')
                            pressure([r for r in rows if r['task'] == task], arm)
                    else:
                        print(tag, arm, len(rows), end=' ')
                        preference(rows, arm)


if __name__ == '__main__':
    main()

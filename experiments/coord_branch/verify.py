"""Independent local archive checks and paired onset accounting using only NumPy."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
NAME = 'GENFP_COORD_BRANCH_2026-12-14'


def read(p):
    return json.loads((ROOT/p).read_text())


def sha(p):
    return hashlib.sha256((ROOT/p).read_bytes()).hexdigest()


def main():
    score = read(NAME+'.json')
    extra = read(NAME+'_DETAIL.json')
    seal = read('locked.json')
    idx = read('evaluated.json')
    assert sha('locked.json')==score['lock']==idx['stamp']['lock']
    assert sha('assess.py')==idx['stamp']['code']
    assert sha('evaluated.json')==score['eval']
    assert sha('summarize.py')==score['source']
    assert sha('diagnose.py')==extra['script'] and sha(NAME+'.json')==extra['summary']
    for label,digest in score['tables'].items():
        assert sha(NAME+'_'+label+'.csv')==digest
    assert sha(NAME+'_RECIPIENT.csv')==extra['location'] and sha(NAME+'_SUBSTITUTE.csv')==extra['compensation']
    for d in ('cpu','cuda'):
        gate = read('gate_'+d+'.json')
        assert gate['stamp']==seal['gates']['stamp'] and gate['seeds']==seal['gates']['seeds']
        for name,digest in gate['stamp'].items():
            assert sha(name)==digest
    for s in (0,1):
        logs = []
        for k in ('point','coord'):
            name = k+str(s)
            meta = seal['trials'][name]
            assert meta['initial']==seal['gates']['seeds'][s]
            assert sha(name+'/e12.pt')==meta['file']
            assert sha(name+'/history.json')==meta['history']
            logs.append(read(name+'/history.json'))
        assert len(logs[0])==len(logs[1])==192
        assert logs[0][0]['loss']==logs[1][0]['loss']
        for x,y in zip(*logs):
            assert all(x[k]==y[k] for k in ('task','head','ids','nom','lr','n'))
            assert all(v['calls']['nominal_calls']==1 and v['calls']['n1_calls']==0 for v in (x,y))
    raw = {name:[] for name in ('tight','wide','nominal')}
    train = {k for r in read('frozen.json')['files'].values() for k in r['keys']}
    seen = set()
    held = []
    for i in range(100):
        path = f'eval/{i}.json'
        assert sha(path)==idx['files'][str(i)]
        header = read(path)
        assert header['stamp']==idx['stamp']
        seen.update(header['keys'])
        for r in header['rows']:
            f = 'eval/'+r['file']
            assert sha(f)==r['sha']
            with np.load(ROOT/f) as blob:
                data = dict(blob)
            x,w,y,z = [data[k] for k in ('x','next','y','prior')]
            assert w.shape[:3]==(15,3,8) and np.array_equal(w[:-1],x[1:])
            donors = np.maximum(y-z,0.)
            assert np.max(np.abs(donors-np.maximum(y-w,0.)))<1e-10
            assert np.max(np.abs(w.sum(3)-1))<1.e-9
            amount = .5*abs(w-y).sum(3)
            assert np.max(abs(amount-.5*abs(z-y).sum(3)))<1.e-10
            room = data['room']
            assert np.isfinite(room).all() and np.isfinite(w).all()
            raw[r['task']].append(room.min(3)>=-1e-4)
            if r['task']=='wide':
                for j in range(8):
                    origin = room[1:,0,j]
                    native = np.all(origin>=-1e-4,axis=1)
                    point = np.all(data['point_room'][:,j]>=-1e-4,axis=1)
                    coord = np.all(data['coord_room'][:,j]>=-1e-4,axis=1)
                    held.append(np.stack([native,point,coord],1))
    assert len(train)==128 and len(seen)==400 and not train&seen
    names = ['sec','point','coord']
    stages = {}
    for task,v in raw.items():
        ok = np.concatenate(v,axis=2)
        assert ok.shape==(16,3,800)
        for k,arm in enumerate(names):
            assert extra['loop'][task][arm]==ok[:,k].sum(1).tolist()
        if task!='wide':
            continue
        for k in [1,2]:
            part = {}
            for t in [2,3,5,10]:
                base,new = ok[t,0],ok[t,k]
                part[t] = {name:[int(select.sum()),int(ok[-1,0,select].sum()),int(ok[-1,k,select].sum())]
                           for name,select in [('both',base&new),('old_only',base&~new),
                                               ('new_only',new&~base),('neither',~base&~new)]}
            fixed = np.stack(held,axis=2)
            gains,lost = [],[]
            for j in range(15):
                gains.append(int((fixed[j,k]&~fixed[j,0]).sum()))
                lost.append(int((~fixed[j,k]&fixed[j,0]).sum()))
            assert sum(gains)==score['metrics'][task]['all'][names[k]]['fixed_gain']
            assert sum(lost)==score['metrics'][task]['all'][names[k]]['fixed_loss']
            stages[names[k]] = dict(cohorts=part,gains=gains,lost=lost)
    (ROOT/(NAME+'_CHECK.json')).write_text(json.dumps(stages,indent=1))
    print('PASS: 128 training / 400 assessment topologies, 4 x 192 updates, 7200 x 15 decisions')
    print({k:(v['cohorts'][3],v['gains'],v['lost']) for k,v in stages.items()})


if __name__=='__main__':
    main()

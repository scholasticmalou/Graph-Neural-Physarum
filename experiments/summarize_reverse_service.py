"""Recompute the offline reverse-service evidence without importing the solver."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent
NAME = 'GENFP_REVERSE_SERVICE_2026-12-13'
EPS = 1e-8
MODES = ('gap', 'tolerance', 'band')


def count_pairs(data):
    out = Counter()
    groups = set()
    topo = set()
    for r in data:
        key = r['shard'], r['index'], r['seed']
        topo.add(r['key'])
        groups.add(key)
        u,v = r['orig'],r['swap']
        pos = u-v > EPS
        flip = u > EPS and v < -EPS
        inner = r['still_interior']
        no_path = max(r[k] for k in ('krp','krq','kfp','kfq')) == 0
        both_equal = r['krp']==r['krq'] and r['kfp']==r['kfq']
        tests = dict(no_path=no_path, same_nonzero=not no_path and both_equal,
                     component_changed=r['component_delta']>EPS,
                     trigger=r['dp']>0, different_source=abs(r['dp']-r['dq'])>EPS,
                     kernel_changed=abs(r['kernel_diff'])>EPS,raw_diff=abs(r['raw_delta'])>EPS,
                     old_ratio=abs(r['base_delta'])>EPS, signal_diff=abs(u-v)>EPS,
                     toward=pos,away=u-v < -EPS, both=flip,
                     opposite=u < -EPS and v > EPS, inner=inner,
                     new_ratio=abs(r['ratio_delta'])>EPS,
                     inner_ratio=inner and abs(r['ratio_delta'])>EPS,
                     inner_toward=inner and r['ratio_delta'] < -EPS,
                     base_both=r['base_score']>EPS and r['base_score']+r['base_delta'] < -EPS and r['interior'],
                     action_both=r['action0']>EPS and r['action1'] < -EPS,
                     action_inner_both=inner and r['action0']>EPS and r['action1'] < -EPS,
                     zero_room=r['room']>=0, within_tol=r['room']>=-1e-4)
        out.update({k:int(v) for k,v in tests.items()})
    return dict(pairs=len(data),cases=len(groups),topologies=len(topo),**out)


def proximal(data):
    if not data:
        return dict(n=0)
    return dict(n=len(data), cases=len(set((r['shard'],r['index'],r['seed'],r['task']) for r in data)),
                full=sum(r['share']==1 for r in data), positive=sum(r['direct']>0 for r in data),
                half=sum(r['share']>=.5 for r in data), stronger=sum(r['direct']>r['local'] for r in data),
                net_stronger=sum(r['net_direct']>r['local'] for r in data),
                **{k:median(r[k] for r in data) for k in ('flow','drop','local','source','share','direct','net_direct','room')})


def main():
    totals,states,near,pairs = Counter(),[],[],[]
    digests={}
    max_error=0.
    for i in range(80):
        for seed in (0,1):
            key = f'{i}_{seed}.json'
            raw = (ROOT/'shards'/key).read_bytes()
            digests[key]=hashlib.sha256(raw).hexdigest()
            part=json.loads(raw)
            assert len(part['states'])==240
            assert all(r['shard']==i and r['seed']==seed for r in part['states'])
            states.extend(part['states'])
            near.extend(part['near'])
            pairs.extend(part['pairs'])
            max_error=max(max_error,part['counts'].pop('max_error',0))
            totals.update(part['counts'])
    assert len(set((r['shard'],r['seed'],r['task'],r['arm'],r['index'],r['t']) for r in states))==38400
    assert totals['extra_gga']==0 and max_error<1e-12
    zero={}
    for name, sample in [('nonnegative',[r for r in states if r['room']>=0]),
                         ('served',[r for r in states if r['room']>=-1e-4]),
                         ('loose',[r for r in states if r['room']/r['scale']>=.02]),
                         ('near_line',[r for r in states if 0<=r['room']/r['scale']<.02]),
                         ('deficit',[r for r in states if r['room']<0]),
                         ('w1',[r for r in states if r['arm']=='w1']),
                         ('e24',[r for r in states if r['task']=='nominal' and r['arm']=='converged'])]:
        zero[name]=dict(n=len(sample),**{m:sum(r[m]==0 for r in sample) for m in MODES},
                        min_m=min((r['room'] for r in sample),default=None),
                        min_norm=min((r['room']/r['scale'] for r in sample),default=None))
    for name,mode in [('nonnegative','gap'),('served','tolerance'),('loose','band')]:
        assert zero[name]['n']==zero[name][mode]
    prox={}
    for group in ('all','tight','wide'):
        low=[r for r in near if r['small'] and (group=='all' or group==r['task'])]
        for key,data in [('all',low),('single',[r for r in low if r['n_in']==1]),('multi',[r for r in low if r['n_in']>1]),
                         ('terminal',[r for r in low if r['outdegree']==0 and r['n_in']==1]),
                         ('above_tol',[r for r in low if r['room'] < -1e-4])]:
            prox[group+'/'+key]=proximal(data)
    flags={}
    for tag in ('cut','t14'):
        for mode in MODES:
            base=[r for r in pairs if r['mode']==mode and tag in r['tag'].split()]
            for part in ('all','relost','fail','success'):
                block=[r for r in base if part=='all' or (part=='relost' and r['relost']) or (part=='fail' and not r['ok']) or (part=='success' and r['ok'])]
                prefix=f'{tag}/{mode}/{part}/'
                for key,sample in [('all',block), ('interior',[r for r in block if r['interior']]),
                                   ('selected',[r for r in block if r['selected'] and tag=='cut']),
                                   ('selected_interior',[r for r in block if r['selected'] and tag=='cut' and r['interior']])]:
                    flags[prefix+key]=count_pairs(sample)
    for mode in MODES:
        chosen=[r for r in pairs if r['mode']==mode and r['selected'] and r['relost']]
        assert len(chosen)==74 and sum(r['immediate'] for r in chosen)==45 and sum(r['terminal'] for r in chosen)==2
        flags['cut/'+mode+'/rescued']=count_pairs([r for r in chosen if r['immediate']])
        flags['cut/'+mode+'/unrecovered']=count_pairs([r for r in chosen if not r['immediate']])
        assert flags[f'cut/{mode}/all/all']['pairs']==1455
        assert flags[f'cut/{mode}/all/interior']['pairs']==1433
        assert flags[f'cut/{mode}/all/interior']['old_ratio']==0
        assert flags[f'cut/{mode}/relost/selected']['pairs']==74
        assert flags[f'cut/{mode}/all/selected']['pairs']==127
        assert flags[f't14/{mode}/all/all']['cases']==36
    out=dict(replay=dict(totals,max_error=max_error),zero=zero,proximal=prox,remote=flags,shards=digests)
    (ROOT/(NAME+'.json')).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for suffix,rows in [('PAIRS',pairs),('LOCAL',[r for r in near if r['small']])]:
        with (ROOT/(NAME+'_'+suffix+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    print(out['replay'],zero)
    for k,v in prox.items():
        if k.startswith('all/') or k.endswith('/all'):print(k,v)
    for k,v in flags.items():
        if k in ('cut/tolerance/all/interior','cut/gap/all/interior','cut/gap/relost/selected','cut/band/all/interior','cut/band/relost/selected','cut/band/relost/selected_interior','cut/band/relost/interior','t14/gap/all/interior','t14/band/all/interior','cut/band/rescued','cut/band/unrecovered'):
            print(k,v)


if __name__=='__main__':
    main()

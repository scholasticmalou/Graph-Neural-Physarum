"""Read-only attribution after the four-arm run. No additional training or checkpoints."""
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path
from statistics import fmean
import math

import torch

from audit_frozen_paths import setup, write_result
from evaluate_service_pair import e, inputs, load, rollout
from summarize_service_pair import REPORT, comparison, paired


@torch.no_grad()
def run(i):
    dest=Path(f'mask/{i}.json')
    file=Path(f'eval/{i}.json')
    data=e.read(file)
    assert data['lock']==e.digest(Path('locked.json'))
    lock=e.read(Path('locked.json'))
    if dest.exists():
        assert e.read(dest)['hash']==e.digest(file)
        return
    examples=inputs(i)
    rows=[]
    keys=e.read(Path(data['tag'])/'seal.json')[data['split']]['keys']
    for s in (0,1):
        m=load('both',s,lock)
        m.service_paths.arm='up'
        for task,batch in examples.items():
            if task=='loose':
                continue
            levels=[]
            def record(mod,args,out):
                state,top=args
                levels.append(state[2].masked_fill(~top.free[:,None],torch.inf).amin((1,2)))
            hook=m.service_paths.register_forward_hook(record)
            try:
                scores=rollout(m,{task:batch})[task]['rows']
            finally:
                hook.remove()
            mins=torch.stack(levels[-15:],1)
            for j,v in enumerate(scores):
                r=data['outputs'][task]['both'+str(s)][j]
                if task=='nominal' and float(mins[j].min())>=.02:
                    assert r['final']==v['final'] and r['obj']==v['obj']
                rows.append(dict(task=task,seed=s,key=keys[data['j']+j],head=data['head'],index=j,
                                 minMargin=float(mins[j].min()),active=int((mins[j]<.02).sum()),masked=v))
    write_result(dest,dict(rows=rows,hash=e.digest(file)))
    print(i,flush=True)


def sign_bin(z):
    a,b=z
    if a>1e-10 and b< -1e-10:
        return 'target'
    if a< -1e-10 and b>1e-10:
        return 'reverse'
    if min(a,b)>1e-10:
        return 'both_in'
    if max(a,b)< -1e-10:
        return 'both_out'
    return 'flat'


def counts(records):
    good=[r for r in records if r['score']['correct']]
    directions=Counter()
    for r in good:
        left=sign_bin(r['main_move'][1])
        right=sign_bin(r['swap_move'][1][::-1])
        directions[left+'_'+right]+=1
    return dict(correct=len(good),direction=dict(directions),
                no_strict_transfer=sum(not r['directed'] for r in good),
                immediate_to_terminal=sum(r['immediate'] and r['terminal'] for r in records),
                original_stayed=sum(r['original']['immediate'] and r['original']['ok'] for r in records),
                original_unbroken=sum(r['original']['immediate'] and not r['original']['reopened'] for r in records),
                original_late=sum(not r['original']['immediate'] and r['original']['ok'] for r in records))


def summarize():
    groups=defaultdict(list)
    hashes={}
    witnesses=defaultdict(list)
    report=e.read(Path(REPORT+'.json'))
    for i in range(100):
        f=Path(f'mask/{i}.json')
        hashes[f.name]=e.digest(f)
        fresh=e.read(f)
        assert fresh['hash']==report['delivery']['files'][str(i)]
        d=e.read(Path(f'eval/{i}.json'))
        tag='prior4' if i<80 else 'holdout'
        for r in fresh['rows']:
            task=r['task']
            v=r['masked']
            out={k:d['outputs'][task][k+str(r['seed'])][r['index']] for k in ('up','both','control')}
            out['masked']=v
            for value in out.values():
                hit=value['first_service']
                value['reopened']=bool(hit is not None and max(value['path'][hit:])>e.TOL)
            for part in ('all','seed'+str(r['seed']),'head'+str(r['head'])):
                groups[f'{tag}/{task}/{part}'].append(dict(r,out=out))
        if i%20<10:
            for s in (0,1):
                path=Path(f'counter/{i}_{s}.json')
                assert e.digest(path)==report['witness']['files'][path.name]
                for r in e.read(path)['rows']:
                    for arm,v in r['outputs'].items():
                        if r['outputs']['control']['inner']:
                            witnesses[f'{tag}/{arm}/inner'].append(v)
                        if r['selected'] and r['relost']:
                            witnesses[f'{tag}/{arm}/relost'].append(v)
    out={}
    for k,rows in groups.items():
        rec=dict(n=len(rows),active=sum(r['active'] for r in rows),minMargin=min(r['minMargin'] for r in rows),
                 exact=sum(r['out']['both']['final']==r['masked']['final'] for r in rows))
        for arm in ('both','up','masked','control'):
            vals=[r['out'][arm] for r in rows]
            rec[arm]=dict(ok=sum(x['ok'] for x in vals),reopened=sum(x['reopened'] for x in vals),
                          relost=sum(x['relost'] for x in vals),clean=sum(x['clean'] for x in vals),
                          area=fmean(x['area'] for x in vals))
        for a,b in (('both','masked'),('masked','up'),('both','up')):
            comp=comparison(rows,a,b)
            comp['cost']=paired(rows,lambda r:math.log(r['out'][a]['obj']/r['out'][b]['obj']),True)
            rec[a+'-'+b]=comp
        out[k]=rec
        if k.endswith('all'):
            print(k,rec['active'],rec['exact'],*[rec[a]['ok'] for a in ('both','masked','up','control')])
    moves={k:counts(v) for k,v in witnesses.items()}
    print(moves['holdout/both/inner'])
    write_result(Path(REPORT+'_mask.json'),dict(groups=out,moves=moves,hashes=hashes,
                 source=e.digest(Path(REPORT+'.json')),code=e.digest(Path(__file__))))


if __name__=='__main__':
    setup()
    Path('mask').mkdir(exist_ok=True)
    with get_context('fork').Pool(16) as pool:
        pool.map(run,range(100),chunksize=1)
    summarize()

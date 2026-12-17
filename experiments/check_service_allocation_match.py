"""Post-hoc sensitivity, same frozen scores. No new graphs, rollouts or fitted parameters.

Check whether the recipient/donor finding survives log matching at both original
TVs. Separate the two sides of S's log-vs-ray difference at minimum TV.
"""
from collections import defaultdict
from multiprocessing import get_context
from statistics import fmean, median
from pathlib import Path
import time
import torch

from audit_service_allocation import (a,c,e,ROOT,JOBS,NAME,CODE,setup,State,write_result,
                                      digest,wealth,head,redirect,track_gga_calls)
from summarize_service_allocation import table, paired

SOURCE=ROOT/(NAME+'.json')
STAMP=digest(SOURCE)
assert STAMP=='9f352293b75244c4d2b20bf13d8464f7f077a1a29c1f6e42e0b08096f4e05bdd'
FROZEN=e.read(SOURCE)
assert FROZEN['code']==CODE


@torch.no_grad()
def run(i):
    tic=time.monotonic()
    path=ROOT/f'block{i}.json'
    assert digest(path)==FROZEN['hashes'][path.name]
    block=e.read(path)
    assert digest(path.with_suffix('.pt'))==block['edges']
    ar=torch.load(path.with_suffix('.pt'),weights_only=True)
    _,g,_,x,_=c.inputs(i)['wide']
    st=State(g)
    rows=[]
    with track_gga_calls() as calls:
        risk=head(st,st.solve(x)) < -e.TOL
        for s in (0,1):
            src=[r for r in block['rows'] if r['seed']==s]
            assert torch.equal(x,ar[s]['x'])
            designs={}
            for k,l in ('SO','OS'):
                raw=ar[s][k+'_raw']
                scale=x.new_tensor([r['info']['scale'+k] for r in src])
                designs[k+k]=a.propose(x,raw,st.co)
                designs[k+l]=a.propose(x,raw*scale[:,None],st.co)
            small=a.tv(x,designs['SS'])<=a.tv(x,designs['OO'])
            for target in ('S','O','shape'):
                if target=='shape':
                    start=ar[s]['S']
                    ref=torch.where(small[:,None],start,designs['SO'])
                else:
                    start,ref=designs['S'+target],designs['O'+target]
                alt={'base':start,'ref':ref}
                for side,sign in [('in',1),('out',-1)]:
                    # A single shared recipient can differ by only the TV bisection residual.
                    own=(sign*(start-x)).relu()
                    goal=(sign*(ref-x)).relu()
                    assert (own.sum(1)-goal.sum(1)).abs().max()<1e-11
                    goal*=own.sum(1,keepdim=True)/goal.sum(1,keepdim=True)
                    same=(goal-own).abs().sum(1)<1e-11
                    aligned=torch.where(same[:,None],start,x+sign*goal)
                    alt[side],_=redirect(x,start,aligned,sign)
                scores={k:wealth(st,st.solve(v),x,v,risk) for k,v in alt.items()}
                tv=scores['base']['tv']
                assert max(float((v['tv']-tv).abs().max()) for v in scores.values())<1e-8
                for j,r in enumerate(src):
                    z=dict(target=target,i=i,seed=s,index=j,key=r['key'],head=r['head'],panel=r['tag'],
                           tv=float(tv[j]),moved_in=float(a.tv(start,alt['in'])[j]),moved_out=float(a.tv(start,alt['out'])[j]))
                    for k,v in scores.items():
                        z.update({k+'_'+f:val[j].item() for f,val in v.items()})
                    if target=='shape':
                        expected=('S','SS' if small[j] else 'SO')
                    else:
                        expected=('S'+target,'O'+target)
                    for key,cell in zip(('base','ref'),expected):
                        assert abs(z[key+'_gap']-r['cells'][cell]['gap'])<1e-8
                        assert z[key+'_ok']==r['cells'][cell]['ok']
                    rows.append(z)
    return rows,calls.to_dict(),time.monotonic()-tic


def group(rows):
    out=dict(n=len(rows))
    for k in ('base','ref','in','out'):
        out[k]=dict(ok=sum(v[k+'_ok'] for v in rows),new=sum(v[k+'_fresh']>e.TOL for v in rows),
            cured=sum(v[k+'_old']<=e.TOL for v in rows),deep=sum(v[k+'_gap']>=1 for v in rows),
            gap=fmean(v[k+'_gap'] for v in rows))
    for k in ('in','out'):
        out[k].update(gain=sum(v[k+'_ok'] and not v['base_ok'] for v in rows),
                      cost=sum(v['base_ok'] and not v[k+'_ok'] for v in rows),
                      moved=median(v['moved_'+k] for v in rows))
        for field in ('ok','gap'):
            out[k][field+'_delta']=paired(rows,lambda v:v[k+'_'+field]-v['base_'+field])
    return out


def main():
    tic=time.monotonic()
    setup()
    with get_context('fork').Pool(10) as pool:
        shards=pool.map(run,JOBS,chunksize=1)
    data=[r for rows,_,_ in shards for r in rows]
    assert len(data)==2400
    groups=defaultdict(list)
    for v in data:
        for k in ('all','seed'+str(v['seed']),'head'+str(v['head']),v['panel']):
            groups[v['target']+'_'+k].append(v)
    table('match',data)
    out=dict(code=digest(Path(__file__)),source=STAMP,table=digest(ROOT/(NAME+'_match.csv')),
             groups={k:group(rows) for k,rows in groups.items()},
             calls={k:sum(c[k] for _,c,_ in shards) for k in shards[0][1]},seconds=time.monotonic()-tic)
    write_result(ROOT/(NAME+'_match.json'),out)
    print('CHECKED',len(data),out['table'],out['calls'],out['seconds'])


if __name__=='__main__':
    main()

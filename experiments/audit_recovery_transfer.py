"""Apply the exact same offline W1 risk rule to the untouched tight/wide histories."""
from multiprocessing import get_context
from pathlib import Path
import torch

from audit_warning_recovery import ROOT,TIGHT,LOCK,e,a,c,State,setup,model,digest,write_result,track_gga_calls
from probe_warning_risk import branch


@torch.no_grad()
def run(i):
    inputs=c.inputs(i)
    src=e.read(ROOT/f'audit_{i}.json')
    assert src['lock']==LOCK
    rows=[]
    with track_gga_calls() as calls:
        for task in ('tight','wide'):
            old,g,x0,x,_=inputs[task]
            st=State(g)
            for s in (0,1):
                m=model('shared',s)
                h=a.prefix(m,old,x0,x,st.co,st.top)
                assert not h[...,32:].any()
                vals=branch(m,g,x,None,True,history=h)
                ref=[z for z in src['rows'] if z['task']==task and z['seed']==s]
                for v,z in zip(vals,ref,strict=True):
                    fresh=z['out']['11']
                    assert v['gate'][0]==v['stimulus'][0]==1
                    assert abs(v['path'][0]-fresh['path'][0])<1e-7
                    assert abs(v['power'][0]/fresh['power'][0]-1)<1e-8
                    assert abs(v['tv'][0]-fresh['tv'][0])<1e-10
                    rows.append(dict(key=z['key'],task=task,head=z['head'],seed=s,probe=v))
    assert len(rows)==32
    write_result(ROOT/f'transfer_{i}.json',dict(lock=LOCK,code=digest(Path(__file__)),
                 rule=digest(ROOT/'probe_warning_risk.py'),rows=rows,calls=calls.to_dict()))
    print(i,flush=True)


if __name__=='__main__':
    setup()
    with get_context('fork').Pool(12) as pool:
        pool.map(run,TIGHT,chunksize=1)

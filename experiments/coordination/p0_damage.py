"""P0-A. Frozen initial-state leverage and matched physical exchanges, no policy tuning."""
import sys
import json
from pathlib import Path
import numpy as np
import torch
from src.genfp.resource_frames import transport
from src.genfp import design
from experiments.baselines.service_metrics import numerical
from experiments.unification.replay_release import case,load
from experiments.baselines.external_admission import TASKS,select

ROOT=Path(__file__).resolve().parent


@torch.no_grad()
def block(name,sample,history):
    ds,task=case('micro',name.split('/')[1],sample)
    x=ds.initial
    valid=ds.chart.edge_mask
    ix=torch.arange(len(x))
    obs=ds.observe(x,reference=False)
    eq=task.policy_input(obs)
    m=eq.service.margin(eq.state)
    j=m.masked_fill(~eq.service.mask,torch.inf).argmin(1)
    w=(-m/.01).masked_fill(~eq.service.mask,-torch.inf).softmax(1)
    frame,_=transport(ds,x,eq)
    price=frame.present(w)
    ref={}
    for s in (0,1):
        old=design(load(Path('models'),s,'cpu'),ds,task)
        assert torch.equal(old.shares[0],x)
        ref[f'old{s}']=(old.shares,old.margin)
        arr=history[s]
        xx=torch.from_numpy(arr[f'{name}/full/x']).transpose(0,1)
        assert torch.equal(xx[0],x)
        ref[f'v{s}']=(xx,torch.from_numpy(arr[f'{name}/full/m']).T)
    md=numerical(ds,task,16,False)[0]
    def get(y):
        ds.chart.require_feasible(y)
        o=ds.observe(y,reference=False)
        return task.score(o,obs)[1],o.equilibrium.state.q[ix,j]
    ref['md']=(md,torch.stack([get(y)[0] for y in md]))
    q0=eq.state.q[ix,j]
    scale=eq.service.scale[ix,j]
    def inspect(y):
        m,q=get(y)
        delta=y-x
        field,=eq.response.forward(eq.response.pulse(delta))
        slope=field.q[ix,j]*q0.sign()/scale
        return dict(worst=m,q=q,change=(q.abs()-q0.abs())/scale,slope=slope,
                    tv=delta.abs().sum(1)/2)
    rows=[]
    for key,(xx,gap) in ref.items():
        ok=gap>=0
        first=torch.where(ok.any(0),ok.long().argmax(0),gap.argmax(0))
        y=xx[first,ix]
        actual=get(y)[0]
        torch.testing.assert_close(actual,gap[first,ix],rtol=1.e-6,atol=1.e-7)
        d=y-x
        # Partition recipients by largest vs rest; divide each donor in the same ratio.
        inc=d.relu()
        top=inc.argmax(1)
        chosen=torch.zeros_like(x)
        chosen[ix,top]=inc[ix,top]
        share=chosen.sum(1,True)/inc.sum(1,True).clamp_min(1e-18)
        first_piece=chosen-share*(-d).relu()
        assert first_piece.sum(1).abs().max()<1e-9
        one=inspect(x+first_piece)
        other=inspect(y-first_piece)
        joint=inspect(y)
        step=inspect(xx[1])
        rank=((price>price[ix,top,None])&valid).sum(1)+1
        size=((x<=x[ix,top,None])&valid).sum(1)/valid.sum(1)
        info=dict(initial=gap[0],solved=ok.any(0).double(),t=first,dominant=top,
                  q0=q0,rank=rank,count=valid.sum(1),size=size,stock=x[ix,top],
                  share=share[:,0],effect=price[ix,top],interact=joint['change']-one['change']-other['change'],
                  solo=one['change'],rest=other['change'],**joint)
        info.update({'step_'+k:v for k,v in step.items()})
        for s in (0,1):
            delta=ref[f'v{s}'][0][1]-x
            tv=delta.abs().sum(1)/2
            amount=torch.minimum(step['tv'],tv)
            left=inspect(x+(xx[1]-x)*(amount/step['tv'].clamp_min(1e-18))[:,None])
            right=inspect(x+delta*(amount/tv.clamp_min(1e-18))[:,None])
            assert (left['tv']-right['tv']).abs().max()<1e-9
            info[f'matched{s}']=left['worst']-right['worst']
            info[f'early{s}']=delta[ix,top]
        for i in range(len(x)):
            rows.append(dict(case=f'{name}/{i}',method=key,**{k:float(t[i]) for k,t in info.items()}))
    return rows


if __name__=='__main__':
    torch.set_num_threads(1)
    select()
    hist=[np.load(Path(sys.argv[1])/f'micro_{s}.npz') for s in (0,1)]
    rows=[]
    jobs=torch.load(TASKS/'public/tasks.pt',weights_only=True,map_location='cpu')
    for k,v in jobs.items():
        if v['kind']=='micro':
            for tag,sample in v['blocks'].items():
                if tag.endswith('_event'):
                    rows+=block(k+'/'+tag,sample,hist)
                    print(tag,len(rows))
    assert len(rows)==223*5
    (ROOT/'damage.json').write_text(json.dumps(rows,allow_nan=False))

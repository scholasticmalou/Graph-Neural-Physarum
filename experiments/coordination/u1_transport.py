"""U1 response frames for implicit equilibrium tasks. No domain-specific network."""
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

from src.genfp.coordination import ResourcePolicy,Frame,sat
from src.box_softmax import box_softmax
from src.determinism import sha256_file
from experiments.baselines import transfer_data as tr, two_domain_data as mi
from experiments.unification.replay_release import case

OUT=Path(__file__).resolve().parent
KINDS={'power':'elec','function':'paired','micro':'micro'}


def unit(v,mask):
    mean=v.abs().masked_fill(~mask,0).sum(1,True)/mask.sum(1,True)
    return v/mean.clamp_min(1e-15)


def frame(ds,x,eq):
    state,r,obj,top=eq.state,eq.response,eq.service,eq.top
    valid=top.edge_mask
    q,drop=state.q,eq.transport.drop
    w=eq.transport.power_weight[:,None]
    power=(q*drop).sum(1,True).clamp_min(1e-20)
    # Direct and indirect variation of log power plus nodal cost.
    marginal=r.transpose(w*drop/power,w*r.net(q)/power+(1-w)*eq.cost_weights)
    grad=marginal*r.multiplier*r.positive
    centered=grad-(grad*x).sum(1,True)
    drive=unit(centered,valid)
    logx=x.masked_fill(~valid,1.).log()
    probe=box_softmax(logx-sat(drive,1.),ds.chart)-x
    delta,=r.forward(r.pulse(probe))
    predicted=eq.estimate(delta)
    m=obj.margin(state)
    z=obj.margin(predicted)-m
    def pull(weight):
        coefficient=obj.pull(r,weight,predicted,state)
        return coefficient*r.multiplier*r.positive*x
    def request(v):
        return obj.on_objects(top,v).masked_fill(~obj.mask,0.)
    def execute(use):
        return box_softmax(logx-8*use,ds.chart),torch.ones_like(power)
    stock=x/ds.initial.masked_fill(~valid,1.)
    density=q*drop/x.masked_fill(~valid,1.)
    local=torch.stack((unit(q.abs(),valid).log1p(),unit(drop.abs(),valid).log1p(),
                       sat(unit(density,valid),1.),torch.sigmoid(-drive),torch.sigmoid(drive).log1p()),2)
    return Frame(valid,obj.mask,sat(stock,1.),local,m,torch.ones_like(m),(-m).relu(),
                 sat((grad*x).sum(1),1.),probe/ds.initial.masked_fill(~valid,1.),z,pull,
                 lambda t:obj.on_edges(top,t),request,execute),grad


def rollout(net,ds,task,mode='full',steps=15):
    x=ds.initial
    state=None
    history=[]
    loss=[]
    for i in range(steps+1):
        obs=ds.observe(x,reference=False)
        if i==0:
            first=obs
        cost,margin,ok=task.score(obs,first)
        history.append((x,cost,margin,ok))
        if i:
            value=(cost/first.power).log() if task.power_weight is None else cost
            obj=obs.equilibrium.service
            gap=(-obj.margin(obs.equilibrium.state)).relu()
            penalty=gap.amax(1)+gap.sum(1)/obj.mask.sum(1).clamp_min(1)
            loss.append(value+4*penalty)
        if i<steps:
            f,_=frame(ds,x,task.policy_input(obs))
            x,state,_=net(f,state,ablation=mode)
    path,cost,gap,ok=[torch.stack(col,1) for col in zip(*history)]
    return (torch.stack(loss).mean()+loss[-1].mean())*.5,(path,cost,gap,ok)


def batches(kind,seed,epoch):
    if kind=='micro':
        yield from mi.batches(mi.unpack('micro_train'),kind,epoch,seed)
    else:
        yield from tr.batches(kind,tr.suite(kind,'train'),epoch,seed)


def header():
    return {str(p.name):sha256_file(p) for p in (Path(__file__),OUT/'src/genfp/coordination.py',
            tr.DIR/'seal.json',mi.BASE/'manifest.json')}


def gate():
    torch.manual_seed(127)
    result={}
    for k in KINDS:
        net=ResourcePolicy().double()
        ds,task=next(batches(k,0,0))
        obs=ds.observe(ds.initial,reference=False)
        f,grad=frame(ds,ds.initial,task.policy_input(obs))
        # Check a feasible directional slope using independent nonlinear evaluations.
        d=f.probe*ds.initial
        eps=1e-5
        def native(delta):
            o=ds.observe(ds.initial+delta*d,reference=False)
            cost=task.score(o,obs)[0]
            return (cost/obs.power).log() if task.power_weight is None else cost
        slope=(native(eps)-native(-eps))/(2*eps)
        analytic=(grad*d).sum(1)
        err=float((analytic-slope).abs().max())
        assert err<1e-5,(k,err)
        opt=torch.optim.Adam(net.parameters(),lr=.003)
        for _ in range(2):
            opt.zero_grad()
            loss,(p,_,_,_)=rollout(net,ds,task)
            assert torch.isfinite(p).all() and (p.sum(-1)-1).abs().max()<1e-9
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            assert norm>0
            opt.step()
        result[k]=[err,float(norm)]
    print(result)
    (OUT/'transport_gate.json').write_text(json.dumps(dict(pin=header(),gate=result)))


def fit(kind,seed):
    pin=header()
    assert pin==json.loads((OUT/'transport_gate.json').read_text())['pin']
    torch.manual_seed(seed)
    net=ResourcePolicy().double()
    opt=torch.optim.Adam(net.parameters(),lr=.003)
    dest=OUT/f'{kind}_{seed}.pt'
    hist=[]
    if dest.exists():
        last=torch.load(dest,weights_only=True)
        assert last['pin']==pin
        net.load_state_dict(last['weights'])
        opt.load_state_dict(last['opt'])
        hist=last['hist']
    for epoch in range(len(hist),16):
        now=time.perf_counter()
        opt.param_groups[0]['lr']=float(.0003+.00135*(1+np.cos(epoch*np.pi/15)))
        values=[]
        for ds,task in batches(kind,seed,epoch):
            opt.zero_grad(set_to_none=True)
            loss,_=rollout(net,ds,task)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            values.append(loss.item())
        hist.append((epoch,len(values),float(np.mean(values)),time.perf_counter()-now))
        print(kind,seed,hist[-1],flush=True)
        tmp=dest.with_suffix('.tmp')
        torch.save(dict(weights=net.state_dict(),opt=opt.state_dict(),hist=hist,pin=pin),tmp)
        tmp.replace(dest)
    dest.with_suffix('.json').write_text(json.dumps(dict(hist=hist,sha=sha256_file(dest))))


@torch.no_grad()
def evaluate(kind,seed):
    net=ResourcePolicy().double()
    dest=OUT/f'{kind}_{seed}.pt'
    assert sha256_file(dest)==json.loads(dest.with_suffix('.json').read_text())['sha']
    snap=torch.load(dest,weights_only=True)
    assert snap['pin']==header() and len(snap['hist'])==16
    net.load_state_dict(snap['weights'])
    jobs=torch.load(tr.TASKS/'public/tasks.pt',weights_only=True,map_location='cpu')
    tr.select()
    record={}
    for name,packet in jobs.items():
        if packet['kind']!=KINDS[kind]:
            continue
        for block,sample in packet['blocks'].items():
            ds,task=case(packet['kind'],block,sample)
            for mode in ('full','fixed','anonymous'):
                if seed and mode=='fixed':
                    continue
                _,arrays=rollout(net,ds,task,mode)
                assert (arrays[0].sum(2)-1).abs().max()<1e-9
                for field,a in zip(('x','j','m','success'),arrays):
                    record[f'{name}/{block}/{mode}/{field}']=a.numpy()
    np.savez_compressed(OUT/f'{kind}_{seed}.npz',**record)


if __name__=='__main__':
    torch.set_num_threads(1)
    mi.BASE=Path(sys.argv[1])/'split'
    if sys.argv[2]=='gate':
        gate()
    else:
        k,seed=sys.argv[3],int(sys.argv[4])
        if sys.argv[2]=='fit':
            fit(k,seed)
        else:
            evaluate(k,seed)

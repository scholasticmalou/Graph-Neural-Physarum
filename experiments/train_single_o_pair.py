"""Paired O continuation. Launched with the locked service_gates_lab.sh environment."""
from dataclasses import replace
import math
from pathlib import Path
import sys
import time

import torch

from genfp_single_preview import SingleWater, candidate, proposal_slots, local_water_change
from evaluate_service_gates import a, c, e, setup, digest, track_gga_calls, write_result
from train_conditional_helpers import schedule, STAMP, u
from train_global_convergence import cost_loss
from src.hanoi_hydraulics import HW_ALPHA, HW_KAPPA

ROOT=Path(__file__).resolve().parent
NAME='GENFP_SINGLE_O_PAIR_2026-12-14'
ARMS=('plain','preview')
N=192
HASHES=('45c3b0badf13363d501063b07732b4b4ad1ad3ef9bb030ce7888caa1a6faaca7',
        'a57cd1c7c7ed95e5c930ce17c37b8578651568b38643c1f0c5be28989169f11e')


def sources():
    files=[ROOT/(NAME+'.md'),Path(__file__),ROOT/'genfp_single_preview.py',
           Path('train.pt'),Path('panels.pt'),Path('prev/locked.json')]
    files += [Path(sys.modules[k].__file__) for k in ('train_condition','train_closedloop',
              'train_conditional_helpers','train_global_convergence','src.genfp_conditional',
              'src.genfp_service_paths','src.genfp_receiver_gnn','src.box_softmax',
              'src.physical_observables','src.hanoi_hydraulics')]
    for s in (0,1):
        p=Path(f'prev/out/both{s}/e24.pt')
        assert digest(p)==HASHES[s]
        files.extend([p,Path(f'prior/out/margin{s}/manifest.json')])
        for h in (0,1):
            files += [cache(s,h,k) for k in ('loose','nominal','wide','tight')]
    return {str(p):digest(p) for p in files}


def cache(s,h,k):
    return Path(f'cache/{s}_{h}.pt' if k=='loose' else f'previous/cache/{s}_{h}_{k}.pt')


def make(mode,s,device='cpu'):
    with torch.random.fork_rng(devices=[]):
        original=c.historical('both',s).eval()
        assert sum(p.numel() for p in original.parameters())==26641
        torch.random.default_generator.manual_seed(1300+s)
        m=SingleWater(original,mode).double().to(device)
        assert sum(isinstance(p,torch.nn.GRUCell) for p in m.modules())==1
        assert sum(p.numel() for p in m.parameters())==26875
        return m


def params(m):
    return a.sha256_tensors({k:v.detach().cpu() for k,v in m.state_dict().items()})


def plan(s):
    return list(schedule(s))[:N]


def gates(device):
    a.enable_strict_determinism(31)
    block=a.blocks('train')[1]
    ids=torch.arange(2)
    batch=u.twins(block,ids,ids,'wide',device)
    _,g,_,x=batch
    chart,top=a.ADAPTER.coordinates(g),a.prepare_topology(g)
    obs=a.fields(g,chart,top,x)
    q=obs.service_state[1]
    m=make('preview',0,device)
    p=make('plain',0,device)
    assert params(m)==params(p)
    base=m.body.bind_graph(g,top)
    args=(obs,top,None,chart,x,x)
    act,h=base(*args)
    y=candidate(x,act,chart)
    for model in (p,m):
        aa,hh=model.bind_graph(g,top)(*args)
        assert torch.equal(aa,act) and torch.equal(h,hh)
    slots,delta,bal=proposal_slots(x,y,chart,top,q,local_water_change)
    def hw(f):
        return f*(f.square()+1e-28).pow(.5*(HW_ALPHA-1))
    ratio=y.masked_fill(~chart.edge_mask,1.)/x.masked_fill(~chart.edge_mask,1.)
    torch.testing.assert_close(hw(q+delta),hw(q)*ratio[:,None].pow(HW_KAPPA/chart.exponent),rtol=1e-9,atol=1e-13)
    manual=delta @ top.incidence(torch.double)
    torch.testing.assert_close(manual,bal,atol=1e-12,rtol=1e-10)
    assert delta.abs().max()>0 and bal.abs().max()>0
    z0=proposal_slots(x,x,chart,top,q,local_water_change)
    assert not z0[1].any() and not z0[2].any()
    perm=torch.arange(x.size(1)-1,-1,-1,device=device)
    tc=replace(chart,lengths=chart.lengths[:,perm],edge_mask=chart.edge_mask[:,perm])
    tp=replace(top,edge_index=top.edge_index.flip(1)[:,:,perm],edge_mask=top.edge_mask[:,perm])
    flipped=proposal_slots(x[:,perm],y[:,perm],tc,tp,-q[:,:,perm],local_water_change)
    torch.testing.assert_close(flipped[0],slots[:,perm],atol=1e-11,rtol=1e-11)
    torch.testing.assert_close(flipped[2],bal,atol=1e-11,rtol=1e-11)
    pad=torch.nn.functional.pad
    tp=replace(top,edge_index=pad(top.edge_index,(0,1)),edge_mask=pad(top.edge_mask,(0,1)))
    tc=replace(chart,lengths=pad(chart.lengths,(0,1)),edge_mask=tp.edge_mask)
    padded=proposal_slots(pad(x,(0,1)),pad(y,(0,1)),tc,tp,pad(q,(0,1)),local_water_change)
    assert not padded[0][:,-1].any()
    torch.testing.assert_close(padded[0][:,:-1],slots,atol=1e-11,rtol=1e-11)
    test=y.detach().requires_grad_(True)
    direction=torch.sin(torch.arange(test.numel(),device=device,dtype=x.dtype).reshape_as(x))*test.detach()
    def value(v):
        f=proposal_slots(x,v,chart,top,q,local_water_change)[0]
        return f.square().sum()
    grad,=torch.autograd.grad(value(test),test)
    analytic=(direction*grad).sum()
    finite=(value(test+1e-6*direction)-value(test-1e-6*direction))/2e-6
    torch.testing.assert_close(analytic,finite,rtol=1e-5,atol=1e-6)
    ledgers=[]
    with torch.no_grad():
        for model in (m.body,p,m):
            with track_gga_calls() as count:
                path=u.t.steps(model,'path',*batch)[0]
            ledgers.append(count.to_dict())
            if model is m.body:
                ref=path
            else:
                assert all(torch.equal(z,b) for z,b in zip(path,ref,strict=True))
    assert ledgers[0]==ledgers[1]==ledgers[2]
    with torch.no_grad():
        m.head.net[-1].weight.fill_(.01)
    moved,_=m.bind_graph(g,top)(*args)
    assert (moved-act).abs().max()>1e-9
    cand=candidate(x,moved,chart)
    chart.require_feasible(cand)
    cand.square().sum().backward()
    norms=[float(z.grad.norm()) for z in (m.body.readout.weight,m.body.memory.weight_ih,
                                          m.head.net[0].weight,m.head.net[-1].weight)]
    assert all(math.isfinite(v) and v>0 for v in norms)
    data=dict(device=device,verified=True,hashes=sources(),cost=ledgers[0],norms=norms,
              vjp=float(analytic.detach()),fd=float(finite.detach()),seed_hashes=[params(make('plain',s)) for s in (0,1)])
    write_result(ROOT/f'gate_{device}.json',data)
    print('PASSED',device,norms,data['cost'])


def check():
    cpu,gpu=(e.read(ROOT/f'gate_{d}.json') for d in ('cpu','cuda'))
    assert cpu['verified'] and gpu['verified'] and cpu['hashes']==gpu['hashes']==sources()
    assert cpu['seed_hashes']==gpu['seed_hashes']
    return cpu


def train(mode,s):
    assert mode in ARMS and s in (0,1)
    gate=check()
    env=a.enable_strict_determinism(3+100*s)
    root=ROOT/(mode+str(s))
    root.mkdir(exist_ok=True)
    if (root/'done.json').exists():
        assert digest(root/'e12.pt')==e.read(root/'done.json')['weights']
        return
    m=make(mode,s).train()
    stamp=params(m)
    assert stamp==gate['seed_hashes'][s]
    rows=plan(s)
    for record,prior in zip(rows,[item for row in e.read(Path(f'prev/out/both{s}/history.json'))[:12]
                                   for item in row['updates']],strict=True):
        task,ids,nom,h=record
        assert (ids.tolist(),nom.tolist(),h)==(prior['strict'],prior['normal'],prior['head'])
    opt=torch.optim.AdamW([dict(params=m.body.parameters()),dict(params=m.head.parameters())],
                          lr=a.LR,weight_decay=a.WEIGHT_DECAY)
    refs={}
    for h in (0,1):
        for k in ('loose','nominal','tight','wide'):
            ref=torch.load(cache(s,h,k),weights_only=True)
            assert ref['model']==STAMP['weights'][('w1' if k in ('nominal','loose') else 'margin')+str(s)]
            refs[h,k]=ref['y']
    blocks=a.blocks('train')
    normals=u.c.normal('train')
    log=[]
    costs=[]
    resume=root/'progress.pt'
    if resume.exists():
        obj=torch.load(resume,weights_only=True)
        assert obj['source']==gate['hashes'] and obj['init']==stamp
        log,costs=obj['log'],obj['costs']
        m.load_state_dict(obj['params'])
        opt.load_state_dict(obj['opt'])
    for i in range(len(log),N):
        start=time.monotonic()
        task,ids,nom,h=rows[i]
        opt.zero_grad(set_to_none=True)
        rate=.00025+.001125*(1+math.cos(math.pi*i/(N-1)))
        opt.param_groups[1]['lr']=rate
        with track_gga_calls() as calls:
            terms=u.terms(m,u.twins(blocks[h],ids,ids,task),refs[h,task][ids],
                          refs[h,'loose'][ids],False,cost_loss=cost_loss)
            (terms.sum()/3).backward()
            normal=cost_loss(u.c.result(m,u.t.nominal(normals[h],nom)),refs[h,'nominal'][nom]).mean()
            (normal/3).backward()
        grad=float(m.head.net[-1].weight.grad.norm())
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),a.GRAD_CLIP,error_if_nonfinite=True)
        opt.step()
        costs.append(calls.to_dict())
        log.append(dict(step=i+1,task=task,head=h,ids=ids.tolist(),nom=nom.tolist(),rate=rate,
                        loss=terms.detach().tolist()+[float(normal.detach())],grad=grad,norm=float(norm),
                        seconds=time.monotonic()-start))
        if (i+1)%16==0:
            ep=(i+1)//16
            tmp=root/'work.tmp'
            torch.save(dict(params=m.state_dict(),opt=opt.state_dict(),log=log,costs=costs,
                            init=stamp,source=gate['hashes']),tmp)
            tmp.replace(resume)
            write_result(root/'history.json',log)
            print(mode,s,ep,round(sum(k['seconds'] for k in log),1),
                  torch.tensor([r['loss'] for r in log[-16:]]).mean(0).tolist(),flush=True)
    calls={k:sum(v[k] for v in costs) for k in costs[0]}
    assert (calls['nominal_calls'],calls['other_calls'],calls['n1_calls'])==(7104,3360,0)
    assert max(t['grad'] for t in log)>0 and params(m)!=stamp
    assert gate['hashes']==sources()
    torch.save(m.state_dict(),root/'e12.pt')
    write_result(root/'done.json',dict(mode=mode,seed=s,env=env,initial=stamp,state=params(m),
                 weights=digest(root/'e12.pt'),calls=calls,history=digest(root/'history.json'),
                 code=digest(Path(__file__)),protocol=digest(ROOT/(NAME+'.md'))))
    print('FINISHED',mode,s,calls)


def lock():
    gate=check()
    all_runs={}
    for seed in (0,1):
        for mode in ARMS:
            label=mode+str(seed)
            folder=ROOT/label
            run=e.read(folder/'done.json')
            assert (run['mode'],run['seed'])==(mode,seed) and run['initial']==gate['seed_hashes'][seed]
            assert run['weights']==digest(folder/'e12.pt') and run['history']==digest(folder/'history.json')
            assert run['code']==digest(Path(__file__))
            history=e.read(folder/'history.json')
            assert len(history)==N
            m=make(mode,seed)
            m.load_state_dict(torch.load(folder/'e12.pt',weights_only=True))
            assert params(m)==run['state']
            if mode=='plain':
                ref,counts=history,run['calls']
            else:
                assert ref[0]['loss']==history[0]['loss']
                for r,w in zip(ref,history,strict=True):
                    assert all(r[k]==w[k] for k in ('task','head','ids','nom','rate'))
                assert all(run['calls'][k]==counts[k] for k in counts if 'iters' not in k)
            all_runs[label]=run
    write_result(ROOT/'sealed.json',dict(gate=gate,runs=all_runs))
    print('LOCKED',digest(ROOT/'sealed.json'))


if __name__=='__main__':
    setup()
    cmd=sys.argv[1]
    if cmd=='gate':
        gates(sys.argv[2])
    elif cmd=='train':
        train(sys.argv[2],int(sys.argv[3]))
    elif cmd=='lock':
        lock()
    else:
        raise ValueError(cmd)

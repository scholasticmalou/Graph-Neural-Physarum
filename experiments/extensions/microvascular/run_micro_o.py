"""Train one independent set of O weights per seed on frozen synthetic capillary data."""
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch
from genfp_micro_o import (MicroO, project, topology, metric, solve, rollout, signal_sources, physics)
from src.determinism import enable_strict_determinism, sha256_file, sha256_tensors

ROOT=Path(__file__).resolve().parent
NAME='GENFP_MICRO_O_2026-12-14'
SPLIT=ROOT/'MICROVASCULAR_SPLITS_V1.pt'
MANIFEST=ROOT/'GENFP_MICROVASCULAR_PROTOCOL_MANIFEST_2026-12-13.json'
SEEDS=(0,1)
TOL=1e-6


def read(p):
    return json.loads(p.read_text())


def save(p,d):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(d,allow_nan=False))
    tmp.replace(p)


def archive():
    assert sha256_file(SPLIT)==read(MANIFEST)['frozen_splits_pt_sha256']=='29c74d399eb2a97355c4d9be2ee091659b0bde9e1ec3ef75551e4ecaa21de86d'
    bundle=torch.load(SPLIT,weights_only=True)
    assert bundle['schema']=='genfp_microvascular_protocol_v1'
    return bundle


def sources():
    files=[ROOT/(NAME+'.md'),ROOT/'genfp_micro_o.py',Path(__file__),Path(physics.__file__),SPLIT,MANIFEST]
    files.extend(Path(sys.modules[m].__file__) for m in ('src.genfp_receiver_gnn','src.neural_physarum_v2',
                  'src.box_softmax','src.genfp_service_paths','src.genfp_global_service','src.physical_observables'))
    return {str(p):sha256_file(p) for p in files}


def data(bundle,k):
    return physics.MicrovascularBatch(**bundle['splits'][k])


def start(g):
    x=g.coordinates().to_shares(g.d_init)
    return x/x.sum(1,keepdim=True)


def init(s,device='cpu'):
    enable_strict_determinism(1410+s)
    m=MicroO().double().to(device)
    assert sum(p.numel() for p in m.parameters())==26641
    assert sum(isinstance(p,torch.nn.GRUCell) for p in m.modules())==1
    return m


def gate(device):
    pack=archive()
    m=init(0,device)
    g=data(pack,'train_64').slice(slice(0,4)).to(device)
    co=g.coordinates()
    x=start(g)
    top=topology(g)
    co.require_feasible(x)
    sol=solve(g,co,x)
    ref=physics.score_microvascular(x,g)
    power,cost=metric(sol,g)
    torch.testing.assert_close(cost,ref['total'],atol=1e-10,rtol=1e-10)
    assert sol['mass_residual'].max()<1e-8 and sol['cap_feasible'].all()
    # A zero-flow edge with an active service floor must inform both ends.
    src=g.capillary_mask.to(x)
    up,down=signal_sources(torch.zeros_like(x),-src,g.capillary_mask,top)
    assert torch.equal(up,down) and up.sum()>0
    tight=replace(g,q_min_capillary=g.q_min_capillary*1.8)
    for name in ('service_paths','summary'):
        with torch.no_grad():
            for z in getattr(m,name).parameters():
                z.add_(.01*torch.randn_like(z))
    act,h=m.decide(tight,top,co,x,sol,None)
    assert not act[~g.edge_mask].any() and not h[~g.edge_mask].any()
    flipped=replace(tight,edge_index=g.edge_index.flip(1))
    with torch.no_grad():
        rev,_=m.decide(flipped,topology(flipped),co,x,solve(flipped,co,x),None)
        torch.testing.assert_close(act,rev,atol=1e-9,rtol=1e-7)
        order=torch.arange(x.shape[1]-1,-1,-1,device=device)
        cols=('lengths','edge_mask','hematocrit','capillary_mask','q_min_capillary','d_init')
        other=replace(tight,edge_index=tight.edge_index[:,:,order],
                      **{k:getattr(tight,k)[:,order] for k in cols})
        out,_=m.decide(other,topology(other),other.coordinates(),x[:,order],
                       solve(other,other.coordinates(),x[:,order]),None)
        torch.testing.assert_close(out,act[:,order],atol=1e-9,rtol=1e-7)
    step=project(x,act,co)
    co.require_feasible(step)
    def objective(z):
        return metric(solve(tight,co,project(x,z,co)),tight)[1].log().mean()
    loss=objective(act)
    deriv,=torch.autograd.grad(loss,act,retain_graph=True)
    direction=torch.randn_like(act)
    with torch.no_grad():
        fd=(objective(act+1.e-6*direction)-objective(act-1.e-6*direction))/2.e-6
    vjp=(deriv*direction).sum()
    torch.testing.assert_close(vjp,fd,atol=1e-6,rtol=1e-5)
    loss.backward()
    norms=[float(t.grad.norm()) for t in (m.service_paths.edge,m.service_paths.node,
                  m.memory.weight_ih,m.load_projection.weight,m.readout.weight,m.summary.net[-1].weight)]
    assert all(v>0 and math.isfinite(v) for v in norms)
    with torch.no_grad(),patch.object(physics,'solve_microvascular_flow',wraps=physics.solve_microvascular_flow) as calls:
        history=list(rollout(m,g))
        assert len(history)==calls.call_count==16
        for r in history:
            co.require_feasible(r.x)
            assert r.sol['mass_residual'].max()<1.e-8
    report=dict(verified=True,code=sources(),device=device,gradients=norms,solves=16,
                mass=max(float(r.sol['mass_residual'].max()) for r in history),fd=float(fd),vjp=float(vjp))
    save(ROOT/f'gate_{device}.json',report)
    print('verified',device,norms,report['mass'])


@torch.no_grad()
def validation(m,g):
    last=list(rollout(m,g))[-1]
    return [int(last.sol['cap_feasible'].sum()),float(last.obj.log().mean())]


def train(s):
    code=sources()
    assert all(read(ROOT/f'gate_{d}.json')['code']==code for d in ('cpu','cuda'))
    pack=archive()
    tr,val=data(pack,'train_64'),data(pack,'val_20')
    m=init(s)
    stamp=sha256_tensors(m.state_dict())
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=1e-4)
    rand=torch.Generator().manual_seed(13000+s)
    root=ROOT/f'o{s}'
    root.mkdir(exist_ok=True)
    if (root/'done.json').exists():
        assert read(root/'done.json')['code']==code
        return
    log=[]
    winner=None
    file=root/'resume.pt'
    if file.exists():
        v=torch.load(file,weights_only=True)
        assert v['code']==code and v['initial']==stamp
        log,winner=v['log'],v['winner']
        opt.load_state_dict(v['opt'])
        m.load_state_dict(v['params'])
        rand.set_state(v['rng'])
    for ep in range(len(log)+1,25):
        tic=time.monotonic()
        m.train()
        order=torch.randperm(64,generator=rand)
        updates=[]
        for step,ids in enumerate(order.split(8)):
            i=(ep-1)*8+step
            lr=.0001+.00045*(1+math.cos(math.pi*i/191))
            opt.param_groups[0]['lr']=lr
            batch=tr.slice(ids)
            opt.zero_grad(set_to_none=True)
            history=list(rollout(m,batch))
            baseline=history[0].obj.detach()
            loss=torch.stack([(history[j].obj/baseline).log() for j in (5,10,15)]).mean()
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            updates.append(dict(loss=float(loss.detach()),lr=lr,grad=float(norm)))
        m.eval()
        ok,logcost=validation(m,val)
        if winner is None or (ok,-logcost)>(winner[0],-winner[1]):
            winner=[ok,logcost,ep]
        log.append(dict(epoch=ep,updates=updates,order=order.tolist(),ok=ok,logcost=logcost,
                        seconds=time.monotonic()-tic))
        dest=root/f'e{ep}.pt'
        tmp=root/'work.tmp'
        torch.save(m.state_dict(),tmp)
        tmp.replace(dest)
        torch.save(dict(log=log,winner=winner,initial=stamp,params=m.state_dict(),
                   opt=opt.state_dict(),rng=rand.get_state(),code=code),tmp)
        tmp.replace(file)
        save(root/'history.json',log)
        print(s,ep,ok,logcost,winner,flush=True)
    assert len(log)==24 and code==sources()
    selected=root/f'e{winner[2]}.pt'
    save(root/'done.json',dict(code=code,seed=s,initial=stamp,epoch=winner[2],selection=winner,
         file=selected.name,weights=sha256_file(selected),log=sha256_file(root/'history.json'),
         updates=192,train_states=192*8*16,val_states=24*20*16,torch=torch.__version__))


def lock():
    stamp=sources()
    result={}
    for s in SEEDS:
        root=ROOT/f'o{s}'
        rec=read(root/'done.json')
        log=read(root/'history.json')
        assert len(log)==24 and rec['code']==stamp and rec['log']==sha256_file(root/'history.json')
        assert rec['weights']==sha256_file(root/rec['file'])
        assert max(log,key=lambda v:(v['ok'],-v['logcost']))['epoch']==rec['epoch']
        assert all(sorted(v['order'])==list(range(64)) and len(v['updates'])==8 for v in log)
        m=init(s)
        assert rec['initial']==sha256_tensors(m.state_dict())
        m.load_state_dict(torch.load(root/rec['file'],weights_only=True))
        assert list(validation(m,data(archive(),'val_20')))==rec['selection'][:2]
        result[str(s)]=rec
    save(ROOT/'sealed.json',result)
    print('SEALED',sha256_file(ROOT/'sealed.json'))


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='gate':
        gate(sys.argv[2])
    elif sys.argv[1]=='train':
        train(int(sys.argv[2]))
    elif sys.argv[1]=='lock':
        lock()
    else:
        raise ValueError(sys.argv[1])

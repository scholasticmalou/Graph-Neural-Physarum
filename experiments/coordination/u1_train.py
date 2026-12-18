"""First unified model. Launch from the archived LP root, with a new output directory."""
import json
from pathlib import Path
import sys
import hashlib
import time
import numpy as np
import torch

from src.genfp.coordination import ResourcePolicy
from u1_matrix import lp_path

ROOT=Path(__file__).resolve().parent
TASKS=('packing','covering')


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def code():
    return [sha(ROOT/p) for p in ('src/genfp/coordination.py','u1_matrix.py','u1_train.py')]


def panels(name,device,split):
    packing=name=='packing'
    if split=='eval':
        path=Path('archive/genfp_baseline_coverage_20261217/lp_solutions.npz')
        assert sha(path)=='f25662ca1213104a88b55608945632e87d4ef05a0603e05cfc1f7cae4dc143d8'
        bank=np.load(path)
        a=np.zeros((100,70,70))
        size=[]
        target=[]
        for j in range(100):
            k=f'{name}/{j:03d}/'
            matrix=bank[k+'A']
            size.append(matrix.shape)
            a[j,:matrix.shape[0],:matrix.shape[1]]=matrix
            target.append(bank[k+'x'].sum())
        size=np.array(size)
    else:
        pin=json.loads(Path('archive/genfp_lp_external_20261217/inputs.json').read_text())
        bank=[]
        for j in (range(5) if split=='train' else [5]):
            f=f'panels/{name}_{j}.npz'
            assert sha(f)==pin['files'][f]
            with np.load(f) as t:
                bank.append((t['a'],t['size'],t['x'].sum(1)))
        a,size,target=[np.concatenate(v) for v in zip(*bank)]
    return tensors(a,size,device,packing),np.asarray(target)


def tensors(a,size,device,packing):
    r,c=size.T
    rows=torch.tensor(np.arange(a.shape[1])[None,:]<r[:,None],device=device)
    cols=torch.tensor(np.arange(a.shape[2])[None,:]<c[:,None],device=device)
    return torch.tensor(a,dtype=torch.double,device=device),rows,cols,1 if packing else -1


def slice_batch(pack,idx):
    return tuple(v[idx] for v in pack[:3])+(pack[3],)


def loss(y,sign):
    cost=-sign*y.sum(2).log()
    return (cost[:,1:].mean()+cost[:,-1].mean())/2


def quality(net,data,opt,arm='full'):
    a,r,c,sign=data
    y=lp_path(net,data,arm)
    bad=(sign*(y@a.mT-1)).masked_fill(~r[:,None,:],0.).amax(2)
    assert y.min()>=0 and y.isfinite().all() and bad.max()<=1.e-7
    assert not y.masked_select(~c[:,None,:]).any()
    gap=1-y.sum(2).cpu().numpy()/opt[:,None]
    assert (sign*gap).min()>=-1e-6
    return (sign*gap),y.cpu().numpy()


def gate(device):
    torch.manual_seed(110)
    net=ResourcePolicy().to(device).double()
    opt=torch.optim.Adam(net.parameters(),lr=.003)
    results={}
    for task in TASKS:
        pack,target=panels(task,device,'valid')
        q=slice_batch(pack,slice(0,10))
        for _ in range(2):
            opt.zero_grad()
            y=lp_path(net,q)
            loss(y,q[-1]).backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            assert norm>0
            opt.step()
        with torch.no_grad():
            a,r,c,s=q
            rows=torch.randperm(a.size(1),device=device)
            cols=torch.randperm(a.size(2),device=device)
            _,base=quality(net,q,target[:10])
            z=lp_path(net,(a[:,rows][:,:,cols],r[:,rows],c[:,cols],s))
            np.testing.assert_allclose(z.cpu().numpy(),base[:,:,cols.cpu().numpy()],atol=1e-9)
            results[task]=float(norm)
    return results


def fit(name,seed):
    assert json.loads((ROOT/'lp_gate.json').read_text())['code']==code()
    torch.manual_seed(seed)
    net=ResourcePolicy().cuda().double()
    opt=torch.optim.Adam(net.parameters(),lr=.003)
    train,_=panels(name,'cuda','train')
    valid,objective=panels(name,'cuda','valid')
    rng=np.random.default_rng(181220+seed)
    file=ROOT/f'{name}_{seed}.pt'
    log=[]
    if file.exists():
        chk=torch.load(file,weights_only=True)
        assert chk['code']==code()
        log=chk['log']
        net.load_state_dict(chk['weights'])
        opt.load_state_dict(chk['optimizer'])
    for epoch in range(8):
        order=torch.tensor(rng.permutation(len(train[0])),device='cuda')
        if epoch<len(log):
            continue
        start=time.perf_counter()
        opt.param_groups[0]['lr']=float(.0003+.00135*(1+np.cos(epoch*np.pi/7)))
        for idx in order.split(128):
            opt.zero_grad(set_to_none=True)
            loss(lp_path(net,slice_batch(train,idx)),train[-1]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            gap,_=quality(net,valid,objective)
        log.append([float(gap.min(1).mean()),time.perf_counter()-start])
        print(name,seed,epoch,log[-1],flush=True)
        tmp=file.with_suffix('.tmp')
        torch.save(dict(weights=net.state_dict(),optimizer=opt.state_dict(),log=log,code=code()),tmp)
        tmp.replace(file)
    file.with_suffix('.json').write_text(json.dumps(dict(log=log,sha=sha(file))))


@torch.no_grad()
def evaluate():
    net=ResourcePolicy().cuda().double()
    for name in TASKS:
        for seed in (0,1):
            f=ROOT/f'{name}_{seed}.pt'
            assert sha(f)==json.loads(f.with_suffix('.json').read_text())['sha']
    for name in TASKS:
        data,opt=panels(name,'cuda','eval')
        record={}
        for seed in (0,1):
            f=ROOT/f'{name}_{seed}.pt'
            state=torch.load(f,weights_only=True)
            assert state['code']==code() and len(state['log'])==8
            net.load_state_dict(state['weights'])
            for arm in ('full','anonymous','fixed'):
                gap,y=quality(net,data,opt,arm)
                record[f'{arm}_{seed}']=y
                print(name,seed,arm,gap.min(1).mean(),gap[:,-1].mean(),flush=True)
        np.savez_compressed(ROOT/f'{name}.npz',**record)


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='gate':
        result={d:gate(d) for d in ('cpu','cuda')}
        print(result)
        (ROOT/'lp_gate.json').write_text(json.dumps(dict(code=code(),result=result)))
    elif sys.argv[1]=='train':
        for name in TASKS:
            fit(name,int(sys.argv[2]))
    elif sys.argv[1]=='eval':
        evaluate()

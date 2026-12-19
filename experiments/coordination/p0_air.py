"""P0-C: pair the base and aligned readouts under the same unidirectional settlement."""
from pathlib import Path
import sys
import time
import json
import numpy as np
import torch
from experiments.coordination.fit_refresh import init, initial_hash, dataset, digest, BATCH, EPOCHS, loss_parts
from experiments.coordination.wireless_external import score, PINS
from src.genfp.coordination import ResourcePolicy
from src.genfp.aligned import AlignedPolicy
from src.genfp import resource_frames as rf

OUT=Path(__file__).resolve().parent/'air'


def build(device,seed,n,aligned):
    ref,order=init(seed,n,device)
    model=(AlignedPolicy() if aligned else ResourcePolicy()).double().to(device)
    if aligned:
        model.lift(ref)
    else:
        model.load_state_dict(ref.state_dict())
    return model,order,dict(start=initial_hash(ref),order=digest(order.cpu().numpy().tobytes()),
                            code=digest(Path(__file__)),frames=digest(Path(rf.__file__)))


def path(model,h,x):
    states=[x]
    hidden=None
    rates=[]
    for _ in range(15):
        f,r=rf.wireless(h,x)
        x,hidden,_=model(f,hidden)
        rates.append(r)
        states.append(x)
    rates.append(rf.wireless(h,x)[1])
    return torch.stack(rates,1),torch.stack(states,1)


def checks(device):
    h,ids,p=dataset('train',device)
    ref=None
    for flag in (False,True):
        net,order,meta=build(device,0,len(ids),flag)
        idx=order[0,:16]
        g,x=h[ids[idx]],p[idx]
        rates,y=path(net,g,x)
        if ref is not None:
            torch.testing.assert_close(y,ref,rtol=0.,atol=1e-12)
        ref=y.detach()
        loss_parts(rates).sum().backward()
        grad=net.read[-1].weight.grad.norm(dim=1)
        assert grad.isfinite().all() and (grad>0).all()
        with torch.no_grad():
            net.read[-1].weight.normal_(0,.02)
            rates,y=path(net,g,x)
            ok=rates[:,:,:50]>=1.5-1.e-8
            assert not (ok[:,:-1]&~ok[:,1:]).any()
            assert y.diff(dim=1).amax()<=1.e-10 and y.diff(dim=1).abs().sum(2).amax()<10+1.e-9
            perm=torch.cat((torch.randperm(50),50+torch.randperm(50))).to(device)
            torch.testing.assert_close(path(net,g[:,perm][:,:,perm],x[:,perm])[1],y[:,:,perm],atol=1.e-8,rtol=1.e-7)
        print(device,flag,grad.tolist())
    return dict(meta=meta,grad=grad.tolist())


def train(flag,seed):
    gate=json.loads((OUT/'gate.json').read_text())
    h,ids,p=dataset('train','cuda')
    hv,iv,pv=dataset('valid','cuda')
    net,order,meta=build('cuda',seed,len(ids),flag)
    assert all(meta[k]==gate['cuda']['meta'][k] for k in ('code','frames'))
    opt=torch.optim.Adam(net.parameters(),lr=.003)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS-1,eta_min=.0003)
    hist=[]
    file=OUT/f'{int(flag)}_{seed}.pt'
    if file.exists():
        saved=torch.load(file,weights_only=True)
        assert saved['meta']==meta
        hist=saved['hist']
        net.load_state_dict(saved['net'])
        opt.load_state_dict(saved['opt'])
        sch.load_state_dict(saved['sch'])
    for epoch in range(len(hist),EPOCHS):
        start=time.perf_counter()
        losses=[]
        for idx in order[epoch].split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss=loss_parts(path(net,h[ids[idx]],p[idx])[0])
            loss.sum().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        with torch.no_grad():
            val=loss_parts(path(net,hv[iv],pv)[0])
            assert val.isfinite().all()
        hist.append(dict(train=torch.stack(losses).mean(0).tolist(),valid=val.tolist(),
                         steps=len(losses),seconds=time.perf_counter()-start))
        if epoch<EPOCHS-1:
            sch.step()
        temp=file.with_suffix('.tmp')
        torch.save(dict(meta=meta,hist=hist,net=net.state_dict(),opt=opt.state_dict(),sch=sch.state_dict()),temp)
        temp.replace(file)
        print(file.name,epoch,hist[-1],flush=True)
    file.with_suffix('.json').write_text(json.dumps(dict(sha=digest(file),hist=hist,meta=meta)))


@torch.no_grad()
def evaluate():
    assert digest(Path('held/draws.npz'))==PINS['fresh']
    batch=np.load('held/draws.npz')
    h=batch['h'][batch['ids']]
    p=batch['p']
    result={}
    for seed in (0,1):
        for flag in (0,1):
            f=OUT/f'{flag}_{seed}.pt'
            assert digest(f)==json.loads(f.with_suffix('.json').read_text())['sha']
            ck=torch.load(f,weights_only=True)
            assert len(ck['hist'])==EPOCHS
            if flag:
                assert meta==ck['meta']
            meta=ck['meta']
            model=(AlignedPolicy() if flag else ResourcePolicy()).double().cuda()
            for mode in (['full','without_current','without_cost','both_off'] if flag else ['full']):
                model.load_state_dict(ck['net'])
                if mode in ('without_cost','both_off'):
                    model.read[-1].weight[1].zero_()
                    model.read[-1].bias[1].zero_()
                if mode in ('without_current','both_off'):
                    model.read[-1].weight[2].zero_()
                    model.read[-1].bias[2].zero_()
                power=torch.cat([path(model,a,b)[1] for a,b in zip(torch.from_numpy(h).cuda().split(128),
                                 torch.from_numpy(p).cuda().split(128))]).cpu().numpy()
                diff=np.diff(power,axis=1)
                assert diff.max()<1e-10 and -diff.sum(2).min()<10+1e-9
                stats=score(h,power)
                ok=stats[:,:,2]<=1e-8
                assert not (ok[:,:-1]&~ok[:,1:]).any()
                result[f'{flag}_{seed}_{mode}']=stats
                if mode=='full':
                    np.save(OUT/f'path_{flag}_{seed}.npy',power)
    np.savez_compressed(OUT/'air.npz',**result)


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='gate':
        (OUT/'gate.json').write_text(json.dumps({d:checks(d) for d in ('cpu','cuda')}))
    elif sys.argv[1]=='train':
        train(bool(int(sys.argv[2])),int(sys.argv[3]))
    elif sys.argv[1]=='eval':
        evaluate()

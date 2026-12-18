"""C6-G. Trace local action geometry and the actual shared residual readout."""
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import c6_attention as c

ROOT=Path(__file__).resolve().parent


def raw(x,m,f,a):
    cap=torch.cat([m.relu(),x[:,50:]],1)
    room=(m+c.mv(f,cap*a)).relu().minimum(x[:,:50])
    return a*torch.cat([room,x[:,50:]],1)


def geometry(x,m,f,a):
    # Freeze the current environment, not the compensation contained in the action.
    with torch.enable_grad():
        u=a.detach().requires_grad_()
        total=raw(x,m,f,u).sum(1)
        derivative=torch.autograd.grad(total.sum(),u)[0]
    return total.detach(),derivative*a*(1-a)


def project(v,n):
    return v-n*(v*n).sum(-1,True)/(n*n).sum(-1,True).clamp_min(1e-30)


@torch.no_grad()
def finite(scene,state,g):
    x,m,f,a=state
    amount,n=geometry(*state)
    tangent=project(g,n)
    valid=(amount<10-1e-7)&(n.norm(dim=1)>1e-7)&(tangent.norm(dim=1)>1e-10)
    scores=[]
    err=[]
    for sign in (0,-1,1):
        shift=.05*sign*tangent/tangent.abs().amax(1,True).clamp_min(1e-20)
        # Solve for a common logit offset after each finite perturbation.
        lo,hi=torch.full_like(amount[:,None],-.051),torch.full_like(amount[:,None],.051)
        for _ in range(39):
            z=shift+(lo+hi)/2
            u=a/(a+(1-a)*torch.exp(-z))
            d=raw(x,m,f,u)
            less=d.sum(1,True)<amount[:,None]
            mid=(lo+hi)/2
            lo,hi=torch.where(less,mid,lo),torch.where(less,hi,mid)
        err.append((d.sum(1)-amount).abs())
        rates=scene.observe(x-d)[1]
        gap=(1.52-rates[:,:50]).relu()
        scores.append(4*gap.mean(1)+gap.topk(5,dim=1).values.mean(1)-rates.mean(1)/3)
    y=torch.stack(scores,1)
    return torch.cat((valid[:,None],y,torch.stack(err,1).amax(1,True)),1).cpu().numpy()


def batch(net,h,x):
    out,features,states=[],[],[]
    def observe(module,inp,value):
        out.append(value)
    def feature(module,inp,value):
        features.append(inp[0].detach())
    def spy(x,m,f,a,mode):
        states.append((x.detach(),m.detach(),f.detach(),a.detach()))
        return original(x,m,f,a,mode)
    original=c.settle
    hooks=[net.message.register_forward_hook(observe),
           net.message.out[-1].register_forward_hook(feature)]
    with patch.object(c,'settle',spy):
        rates=c.forward(net,h,x)
    for hook in hooks:
        hook.remove()
    losses=c.loss_parts(rates)
    weight=net.message.out[-1].weight
    grads=[]
    for loss in losses:
        *local,dw=torch.autograd.grad(loss,(*out,weight),retain_graph=True)
        grads.append(torch.stack(local,1))
        j=torch.stack([p-q for p,q in zip(features[::2],features[1::2])],1)
        torch.testing.assert_close(torch.einsum('bte,btek->k',grads[-1],j),dw[0],atol=1e-11,rtol=1e-9)
    with torch.no_grad():
        totals,normals=zip(*(geometry(*s) for s in states))
        mass=torch.stack(totals,1)
        n=torch.stack(normals,1)
        size=len(x)
        gs=torch.stack([*grads,sum(grads)],2)*size
        tang=project(gs,n[:,:,None,:])
        centered=gs-gs.mean(-1,True)
        jc=j-j.mean(2,True)
        coef=torch.einsum('bte,btek->btk',gs[:,:,2],j)
        dc=torch.einsum('bte,btek->btk',centered[:,:,2],jc)
        dw=coef.sum((0,1))
        # Pure last-layer SGD sensitivity at the same states, without re-rolling.
        pred=j@dw
        sq=lambda v:v.square().sum(-1)
        prod=(gs[:,:,0]*gs[:,:,1]).sum(-1)
        stats=dict(mass=mass,norm=n.norm(dim=2),grad=sq(gs),center=sq(centered),
                   tangent=sq(tang),jac=sq(j).sum(-1),jcenter=sq(jc).sum(-1),
                   pred=sq(pred),pcenter=sq(pred-pred.mean(-1,True)),product=prod,
                   total=coef,diff=dc)
        arrays={k:v.cpu().numpy() for k,v in stats.items()}
        arrays['finite']=finite(c.Refresh(h),states[-1],gs[:,-1,2])
        return arrays


def main():
    torch.set_num_threads(1)
    lock=c.inputs()
    info=json.loads((c.ROOT/'gate.json').read_text())
    assert info["code"]==c.digest(Path(c.__file__))
    bank,ids,starts=c.dataset("train","cuda")
    for seed in (0,1):
        for epoch in (0,6):
            net=c.build(seed,"both","cuda",lock)
            key=f"both_{seed}"
            meta=json.loads((c.ROOT/(key+".json")).read_text())
            assert c.initial_hash(net)==meta["config"]["init"]
            if epoch:
                path=c.ROOT/(key+".pt")
                assert c.digest(path)==meta["sha"]
                net.load_state_dict(torch.load(path,weights_only=True,map_location='cuda')["net"])
            rng=np.random.default_rng(1731100+seed)
            order=rng.permutation(len(ids))
            rows=[batch(net,bank[ids[i]],starts[i]) for i in torch.as_tensor(order,device='cuda').split(96)]
            result={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
            assert all(np.isfinite(v).all() for v in result.values())
            assert result['finite'][:,-1].max()<1e-9
            result['order']=order
            np.savez_compressed(ROOT/f"g{epoch}_{seed}.npz",**result)
            print(seed,epoch,result['finite'][:,0].sum(),result['mass'].shape,flush=True)


if __name__=='__main__':
    main()

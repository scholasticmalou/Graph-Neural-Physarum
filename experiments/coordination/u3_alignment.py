"""Frozen, train/validation-only signed response audit. No derivative enters policy inputs."""
from pathlib import Path
import json
import sys
import torch
import u1_train as lp
import u1_matrix as matrix
from src.genfp.coordination import ResourcePolicy

root=Path(__file__).resolve().parent


def angle(a,b):
    return torch.nn.functional.cosine_similarity(a,b,dim=1)


def inspect(kind,seed):
    net=ResourcePolicy().double()
    net.load_state_dict(torch.load(root/f'{kind}_{seed}.pt',weights_only=True,map_location='cpu')['weights'])
    if kind=='micro':
        import u1_transport as tr
        tr.mi.BASE=Path(sys.argv[1])/'split'
        data=tr.batches(kind,0,0)
    else:
        data=[lp.panels(kind,'cpu','valid')]
    rows=[]
    for ds,task in data:
        x=ds.initial if kind=='micro' else ds[2].double()/ds[2].sum(1,True)
        state=None
        steps=[]
        for i in range(15):
            x=x.detach().requires_grad_()
            if kind=='micro':
                o=ds.observe(x,reference=False)
                f,_=tr.frame(ds,x,task.policy_input(o))
                pressure=f.margin.masked_fill(~f.objects,torch.inf).amin(1)
            else:
                f,real=matrix.lp(*ds[:3],x,ds[3])
                pressure=real.sum(1).log()*ds[3]
            slope,=torch.autograd.grad(pressure.sum(),x)
            slope=slope-(slope*x).sum(1,True)
            with torch.no_grad():
                y,state,detail=net(f,state)
                b=detail['price']
                p=(b-(b*x).sum(1,True))*f.valid
                ideal=slope*f.valid
                dx=y-x
                steps.append(torch.stack([pressure,angle(ideal,p),angle(ideal,dx),
                            (slope*dx).sum(1),dx.abs().sum(1)/2,detail['now'].amax(1)],1))
                x=y
        rows.append(torch.stack(steps,1))
    z=torch.cat(rows)
    result={}
    for j in [0,1,4,14]:
        mask=z[:,j,0]<0 if kind=='micro' else torch.ones(len(z),dtype=torch.bool)
        group=z[mask,j]
        result[j]=[len(group),*group.mean(0).tolist(),(group[:,3]>0).double().mean().item()]
    print(kind,seed,result[0],result[4])
    return result


if __name__=='__main__':
    torch.set_num_threads(1)
    keys=sys.argv[2:]
    vals={f'{kind}_{s}':inspect(kind,s) for kind in keys for s in (0,1)}
    (root/('alignment_'+keys[0]+'.json')).write_text(json.dumps(vals,allow_nan=False))

"""C4-WP: a single shared predictor with a Euclidean projection layer, CPU double."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import importlib.metadata
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn

from experiments.coordination.wireless_external import panel, score, write, sha, OUT

PLAN=Path("experiments/protocols/GENFP_C4_WIRELESS_PROJECTION_2026-12-17.md")


def geometry(h):
    gamma=2**1.5-1
    direct=h.diagonal(dim1=1,dim2=2)
    cross=h-torch.diag_embed(direct)
    u=gamma/direct[:,:50]
    eye=torch.eye(100,dtype=h.dtype).expand(len(h),-1,-1)
    k=eye[:,:50]-u[:,:,None]*cross[:,:50]
    norm=k.norm(dim=2)
    mat=torch.cat([k/norm[...,None],eye,-eye],1)
    rhs=torch.cat([u/norm,torch.zeros_like(direct),-torch.ones_like(direct)],1)
    return mat,rhs


def solve(raw,mat,rhs,training):
    import quadprog
    identity=np.eye(raw.shape[1])
    projected,proj,records=[],[],[]
    for z,c,b in zip(raw,mat,rhs):
        x,_,_,steps,dual,indices=quadprog.solve_qp(identity,z,c.T,b)
        residual=c@x-b
        stats=[max(0.,-residual.min()),abs(x-z-c.T@dual).max(),
               abs(residual*dual).max(),max(0.,-dual.min()),*steps]
        assert max(stats[:4])<1.e-7, stats
        projected.append(x.clip(0.,1.))
        records.append(stats)
        if training:
            # Stable derivative on a fixed face, via its orthonormal row basis.
            active=c[indices-1]
            q=np.linalg.qr(active.T,mode="reduced")[0]
            proj.append(identity-q@q.T)
    return np.stack(projected),np.array(proj),np.array(records)


def project(z,c,b):
    x,jac,stats=solve(z.detach().numpy(),c.numpy(),b.numpy(),z.requires_grad)
    out=torch.from_numpy(x)
    if z.requires_grad:
        out=out+(torch.from_numpy(jac)@(z-z.detach())[:,:,None]).squeeze(2)
    return out,stats


def rates(h,p):
    gain=h.diagonal(dim1=1,dim2=2)
    noise=1+((h-torch.diag_embed(gain))@p.unsqueeze(2)).squeeze(2)
    return torch.log2(1+gain*p/noise)


def split(z,c,b):
    # Lift p to (p,w), w=Kp. Box/single-sided prox and relaxed equality projection.
    k=c[:,:50]
    n=z.shape[1]
    a=torch.cat([k,-torch.eye(50,dtype=z.dtype).expand(len(k),-1,-1)],2)
    at=a.transpose(1,2)
    inv=torch.linalg.solve(a@at,a).transpose(1,2)
    def equal(v):
        return v-(inv@(a@v[:,:,None])).squeeze(2)
    s=z.new_zeros((len(z),n+50))
    record={}
    for j in range(1,401):
        p=equal(s)
        f=2*p-s
        y=torch.cat([((2*z+f[:,:n])/3).clamp(0.,1.),torch.maximum(f[:,n:],b[:,:50])],1)
        s=s+1.7*(y-p)
        if j in (100,400):
            record[str(j)]=equal(s)[:,:n].clone()
    return record


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(4,24),nn.SiLU())
        self.layers=nn.ModuleList([nn.Sequential(nn.Linear(72,24),nn.SiLU()) for _ in range(2)])
        self.read=nn.Linear(24,1)

    def forward(self,h):
        gain=h.diagonal(dim1=1,dim2=2)
        cross=h-torch.diag_embed(gain)
        a=torch.log1p(cross)
        deg,load=cross.sum(2),cross.sum(1)
        mask=(torch.arange(h.size(1))<50).expand_as(gain)
        x=self.encode(torch.stack([mask,torch.log1p(gain),torch.log1p(deg),torch.log1p(load)],2))
        receive=a/a.sum(2,True).clamp_min(1e-14)
        send=a.transpose(1,2)/a.sum(1)[:,:,None].clamp_min(1e-14)
        for step in self.layers:
            x=step(torch.cat([x,receive@x,send@x],2))
        return self.read(x).squeeze(-1).sigmoid()


def gate():
    h,y=panel("train")
    h=torch.from_numpy(h[y][:12])
    c,b=geometry(h)
    torch.manual_seed(28)
    z=torch.rand((len(h),100),dtype=h.dtype,requires_grad=True)
    x,stats=project(z,c,b)
    grad=torch.randn_like(z)
    d=torch.randn_like(z)
    (x*grad).sum().backward()
    step=1e-6
    with torch.no_grad():
        a,_=project(z+step*d,c,b)
        v,_=project(z-step*d,c,b)
        fd=((a-v)*grad).sum(1)/(2*step)
        exact=(z.grad*d).sum(1)
        torch.testing.assert_close(fd,exact,rtol=1e-5,atol=1e-5)
        r=rates(h,x)
        assert r[:,:50].min()>=1.5-1e-8
        np.testing.assert_allclose(r.mean(1),score(h.numpy(),x.numpy()[:,None])[:,0,0])
        # Closed form check for separable lower bounds, absent interference.
        free=torch.diag_embed(torch.full_like(x,5.))
        k,u=geometry(free)
        a=split(torch.zeros_like(x),k,u)["400"]
        q=project(torch.zeros_like(x),k,u)[0]
        torch.testing.assert_close(a,q,rtol=1e-9,atol=1e-10)
        torch.testing.assert_close(q[:,:50],torch.ones_like(q[:,:50])*((2**1.5-1)/5))
    return dict(max_gradient_error=float((fd-exact).abs().max()),
                max_kkt=stats[:,:4].max(0).tolist(),min_rate=float(r[:,:50].min()))


def fit(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    h,y=panel("train")
    train=torch.from_numpy(h[y])
    h,y=panel("valid")
    valid=torch.from_numpy(h[y])
    assert len(train)==473 and len(valid)==69
    model=Predictor().double()
    optimizer=torch.optim.Adam(model.parameters(),lr=.003)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,23,eta_min=.0003)
    shuffle=torch.Generator().manual_seed(1800+seed)
    history=[]
    tick=perf_counter()
    for epoch in range(24):
        model.train()
        losses=[]
        for batch in torch.randperm(len(train),generator=shuffle).split(96):
            inputs=train[batch]
            optimizer.zero_grad()
            p,_=project(model(inputs),*geometry(inputs))
            loss=-rates(inputs,p).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            x,_=project(model(valid),*geometry(valid))
            r=rates(valid,x)
            history.append(dict(epoch=epoch+1,train=-np.mean(losses),valid=float(r.mean()),
                                ok=int((r[:,:50].amin(1)>=1.5-1.e-8).sum())))
        if epoch in (0,11,23):
            print(seed,history[-1],flush=True)
        if epoch<23:
            sched.step()
    dest=OUT/f"projection_{seed}.pt"
    torch.save(model.state_dict(),dest)
    record=dict(seed=seed,epochs=history,weights=sha(dest),params=sum(p.numel() for p in model.parameters()),
                script=sha(__file__),protocol=sha(PLAN),seconds=perf_counter()-tick)
    dest.with_suffix(".json").write_text(json.dumps(record,indent=2))
    return record["seconds"]


@torch.no_grad()
def evaluate():
    h,mask=panel("fresh")
    assert mask.sum()==231
    h=torch.from_numpy(h[mask])
    values={"ids":np.flatnonzero(mask)}
    times={}
    for seed in (0,1):
        model=Predictor().double().eval()
        file=OUT/f"projection_{seed}.pt"
        rec=json.loads(file.with_suffix(".json").read_text())
        assert sha(file)==rec["weights"] and rec["protocol"]==sha(PLAN)
        model.load_state_dict(torch.load(file,weights_only=True))
        tick=perf_counter()
        c,b=geometry(h)
        z=model(h)
        start=perf_counter()
        proj,kkt=project(z,c,b)
        mid=perf_counter()
        dr=split(z,c,b)
        end=perf_counter()
        times[seed]=dict(features_and_net=start-tick,qp=mid-start,split400=end-mid)
        for name,p in [("raw",z),("qp",proj),*dr.items()]:
            values[f"{name}_{seed}"]=p.numpy()
        values[f"kkt_{seed}"]=kkt
    values["constant"]=project(torch.full_like(z,.5),c,b)[0].numpy()
    write("projection",values,dict(times=times,protocol_projection=sha(PLAN),
          backend=importlib.metadata.version("quadprog")),__file__)
    print(times)


if __name__=="__main__":
    torch.set_num_threads(1)
    verify=gate()
    print("gate",verify,flush=True)
    (OUT/"projection_gate.json").write_text(json.dumps(verify,indent=2))
    if "fit" in sys.argv:
        with ProcessPoolExecutor(2,mp_context=get_context("spawn")) as pool:
            print(list(pool.map(fit,[0,1])))
        evaluate()

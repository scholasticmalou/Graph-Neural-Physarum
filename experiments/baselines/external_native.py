"""Small native problems to validate the learning chains, not paper benchmark replication."""
from itertools import product
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from experiments.baselines.external_learning import (CDU, MultiplierSamples, Reading, cdu_step, optimizers,
                                                       dual_target, penalty_update, primal_loss, update)


class Wireless(MultiplierSamples):
    def __init__(self,h,mask):
        self.h,self.constraint = h,mask
        self.valid = torch.ones_like(mask)
        self.static = h.new_empty((*mask.shape,0))
        self.threshold = 1.5*mask.to(h)
        self.shift = h/h.sum(2,True)
        self.bills = 0

    def activate(self,z):
        return z.sigmoid()

    def measure(self,x):
        self.bills += 1
        desired = self.h.diagonal(dim1=1,dim2=2)*x
        cross = self.h.masked_fill(torch.eye(x.size(1),dtype=torch.bool,device=x.device),0.)
        rate = torch.log2(1.+desired/(1.+(cross@x[...,None]).squeeze(-1)))
        return Reading(-rate.sum(1),rate,(self.threshold-rate)*self.constraint)


def channels(b,n):
    h = .35*torch.rand(b,n,n,dtype=torch.double)
    h.diagonal(dim1=1,dim2=2).copy_(3.+8.*torch.rand(b,n,dtype=torch.double))
    mask = torch.arange(n)[None].expand(b,n)<n//2
    return Wireless(h,mask)


def minimum_qos_power(h,mask):
    """Per-channel linear interference fixed point, silencing unconstrained users."""
    sinr = (2.**1.5-1)*mask.double()
    diagonal = h.diagonal(dim1=1,dim2=2)
    mat = torch.diag_embed(diagonal) - sinr[...,None]*(h-torch.diag_embed(diagonal))
    return torch.linalg.solve(mat,sinr[...,None]).squeeze(-1)


def native_radio(cycles=12):
    torch.manual_seed(0)
    a,b = channels(12,8),channels(8,8)
    model = CDU().double()
    opt = optimizers(model)
    initial = b.random_multiplier()
    pmin = minimum_qos_power(b.h,b.constraint)
    possible = ((pmin>=-1.e-9)&(pmin<=1.+1.e-9)).all(1)
    assert (b.measure(pmin.clamp(0.,1.)).violation[possible] <= 1.e-8).all()

    @torch.no_grad()
    def evaluate():
        b.bills = 0
        seq = model(b,initial)
        assert b.bills==len(seq)==7
        for x,lam,y in seq:
            assert (lam>=0).all() and not lam[~b.constraint].any()
            assert ((x>=0)&(x<=1)).all()
            received = (b.h@x[...,None]).squeeze(2)+1.
            diag = x*b.h.diagonal(dim1=1,dim2=2)
            torch.testing.assert_close(y.service,torch.log2(received/(received-diag)))
        x,_,y = seq[-1]
        idx = torch.randperm(8)
        perm = Wireless(b.h[:,idx][:,:,idx],b.constraint[:,idx])
        moved = model(perm,initial[:,idx])
        for (p,l,r),(q,m,s) in zip(seq,moved,strict=True):
            torch.testing.assert_close(p[:,idx],q)
            torch.testing.assert_close(l[:,idx],m)
        return dict(rate=-float(y.cost.mean()),feasible=int((y.violation<=0).all(1).sum()),
                    worst=float(y.violation.max()),calls=b.bills,blocks=len(seq)*4)

    # With no interference the full-power solution is optimal, with a known exact value.
    h = torch.diag(torch.tensor([3.,7.],dtype=torch.double))[None]
    special = Wireless(h,torch.tensor([[True,False]]))
    assert abs(float(special.measure(torch.ones_like(special.threshold)).cost)+5.)<1.e-12
    before = evaluate()
    norms = []
    for _ in range(cycles):
        for primal in (True,False,False,False,False,False):
            old = [p.detach().clone() for p in (model.dual if primal else model.primal).parameters()]
            count = a.bills
            log = cdu_step(model,a,opt,primal)
            assert a.bills-count==(33 if primal else 7)
            norms.append(log["grad"])
            assert all(torch.equal(p,t) for p,t in zip(
                (model.dual if primal else model.primal).parameters(),old,strict=True))
    after = evaluate()
    assert a.bills==cycles*(33+5*7)
    return dict(train=12,eval=8,links=8,before=before,after=after,cycles=cycles,
                feasible_witnesses=int(possible.sum()),peak_required=float(pmin.max()),
                min_grad=min(norms),train_rate_vectors=a.bills*12,mu=model.mu.tolist(),nu=model.nu.tolist())


def native_pdl(outer=6,inner=80):
    torch.manual_seed(0)
    a = torch.randn(9,6,dtype=torch.double)
    assert int(torch.linalg.matrix_rank(a))==6
    train,test = [2*torch.rand(b,9,dtype=torch.double)-1 for b in (128,32)]
    def mlp():
        return nn.Sequential(nn.Linear(9,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,6)).double()
    p,d = mlp(),mlp()
    nn.init.zeros_(d[-1].weight)
    nn.init.zeros_(d[-1].bias)
    op,od = [torch.optim.Adam(net.parameters(),lr=.002) for net in (p,d)]
    decode = lambda z:2*p(z).sigmoid()-1
    def cost(y,z):
        return (y@a.T-z).square().sum(-1)
    @torch.no_grad()
    def evaluate():
        y = decode(test)
        solutions = torch.tensor(list(product([-1.,1.],repeat=6)),dtype=torch.double)
        optimum = cost(solutions[:,None],test[None]).amin(0)
        binary = torch.where(y>=0,1.,-1.).double()
        gap = cost(binary,test)-optimum
        assert gap.min()>-1.e-10
        return dict(max_residual=float((y.square()-1.).abs().max()),
                    mean_residual=float((y.square()-1.).abs().mean()),raw=float(cost(y,test).mean()),
                    binary=float(cost(binary,test).mean()),optimum=float(optimum.mean()),
                    optimal_binary=int((gap.abs()<1.e-8).sum()))
    before = evaluate()
    rho,previous,log = 1.,None,[]
    for _ in range(outer):
        old = d(train).detach()
        for _ in range(inner):
            y = decode(train)
            loss = primal_loss(cost(y,train),y.square()-1.,old,rho,True)
            update(loss,p.parameters(),op)
        target,res = dual_target(old,decode(train).detach().square()-1.,rho,True)
        assert not target.requires_grad
        for _ in range(inner):
            update((d(train)-target).norm(dim=1).mean(),d.parameters(),od)
        log.append(dict(rho=rho,res=res))
        rho,previous = penalty_update(rho,res,previous),res
    return dict(train=128,eval=32,before=before,after=evaluate(),outer=log,inner=inner)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extended",action="store_true")
    extended = parser.parse_args().extended
    torch.set_num_threads(1)
    tick = perf_counter()
    obj = dict(cdu=native_radio(120 if extended else 12),
               pdl=native_pdl(10,500) if extended else native_pdl())
    obj.update(seconds=perf_counter()-tick,torch=torch.__version__)
    out = Path("native_extended.json" if extended else "native.json")
    with out.open("x") as f:
        json.dump(obj,f,indent=2,allow_nan=False)
    print(obj)

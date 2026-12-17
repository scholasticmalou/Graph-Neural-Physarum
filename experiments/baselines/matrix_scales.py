"""Read-only U18 scale audit. No CDU optimization or scoring on evaluation graphs."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from experiments.baselines.matrix_fit import (
    PublicGraph, multiplier, pin, save, sha, init, batches, train_data, pdl_step, ROOT,
)


def parts(a,b):
    aa = a.square().sum()
    ab = a@b
    if aa<=1.e-24:
        raise ArithmeticError("Vanishing objective gradient")
    return dict(ratio=float(b.norm()/a.norm()),parallel=float(ab/aa),
                cosine=float(ab/(a.norm()*b.norm()).clamp_min(1.e-25)),
                opposes=bool(ab<0),reverses=bool(aa+ab<0),
                critical=float(-aa/ab) if ab<0 else None)


def audit(ds,task,domain):
    g = PublicGraph(ds,task)
    z = torch.zeros_like(g.threshold,requires_grad=True)
    state = g.measure(z)
    lam = g.random_multiplier()
    n = g.constraint.sum(1,True)
    assert (n>0).all() and not state.violation[~g.constraint].any()
    def grad(v):
        return torch.autograd.grad(v.sum(),z,retain_graph=True)[0]
    a = grad(state.cost)
    b = grad(lam*state.violation)
    same = grad((lam*n)*(state.violation/n))
    bad = grad(lam*state.violation.relu())
    torch.testing.assert_close(same,b)
    rows = []
    for i in range(len(z)):
        if domain=="micro":
            key = ("D" if ds.top.fixed[i].sum()>1 else "N")+("_event" if ds.occlusion[i].any() else "")
        elif domain=="water":
            key = "unequal" if ds.batch.effective_res_heads(dtype=torch.double)[i,ds.top.fixed[i]].min()<99 else "equal"
        elif domain=="function":
            key = "power" if task.power_weight[i] else "source"
        else:
            key = str(round(float(ds.hot.heat.sum())))
        m = int(n[i])
        gap = (state.violation[i]>0).sum()
        row = dict(domain=domain,setting=key,n=m,excess=int(gap),error=float((b[i]-same[i]).abs().max()),
                   cost_norm=float(a[i].norm()),signed=parts(a[i],b[i]),
                   averaged=parts(a[i],b[i]/m),active_only=parts(a[i],bad[i]))
        rows.append(row)
    return rows


def positive_control():
    # A private copy of one training batch; this never enters the benchmark or a checkpoint.
    ds,task = next(batches("cdu_function",train_data("function"),0,0))
    net,dual,opts = init("pdl",0)
    old = deepcopy(dual).requires_grad_(False)
    base = PublicGraph(ds,task)
    ds = deepcopy(ds)
    ds.service = replace(ds.service,limit=ds.service.limit-.4)
    violated = PublicGraph(ds,task)
    untouched = [p.detach().clone() for p in net.parameters()]
    zero = pdl_step(net,dual,opts,base,1.,old)
    active = pdl_step(net,dual,opts,violated,1.,old)
    positive = float(multiplier(dual,violated).detach().max())
    assert zero["target_max"]==zero["grad"]==0.
    assert min(active["target_max"],active["grad"],positive)>0.
    assert not multiplier(old,violated).any()
    assert all(torch.equal(a,b) for a,b in zip(net.parameters(),untouched))
    return dict(original=zero,forced=active,post=positive)


def main():
    torch.set_num_threads(1)
    rows = []
    for name in ("micro","function","water","heat"):
        data = train_data(name)
        torch.manual_seed(0)
        for epoch in range(2):
            for i,(ds,task) in enumerate(batches("cdu_"+name,data,epoch,0)):
                rows.extend(dict(r,epoch=epoch,batch=i) for r in audit(ds,task,name))
    assert len(rows)==896
    save(ROOT/"scales.json",dict(pin=pin(),code=sha(Path(__file__)),rows=rows,forced=positive_control()))
    print(len(rows),"train-only gradients",flush=True)


if __name__=="__main__":
    main()

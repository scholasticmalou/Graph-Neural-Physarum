"""Paired sampling, one-sided condition terms and post-recovery event accounting."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from summarize_condition import post
from train_condition import plan, contrasts


def test_pairs_hold_marginals_and_change_only_loose_batch():
    row=dict(order=list(range(64)),replay=list(reversed(range(64))))
    plans={k:list(plan(row,k)) for k in ("mix","pair","cross")}
    for batches in plans.values():
        assert sorted(torch.cat([b[1] for b in batches]).tolist())==row["order"]
    for mix,pair,cross in zip(*plans.values(),strict=True):
        assert not torch.isin(mix[0],mix[1]).any()
        assert torch.equal(pair[0],pair[1])
        assert all(torch.equal(mix[i],pair[i]) for i in (0,2))
        assert all(torch.equal(u,v) for u,v in zip(pair,cross,strict=True))


def test_cross_zero_at_equal_or_better_and_no_reference_gradient():
    a,b,x,y=[torch.ones(2,15,3,dtype=torch.double,requires_grad=True) for _ in range(4)]
    assert sum(contrasts(a,b,x,y)).item()==0
    assert sum(contrasts(.5*a,b,.5*x,y)).item()==0
    sum(contrasts(2*a,b,2*x,y)).backward()
    assert a.grad.sum()>0 and x.grad.sum()>0 and b.grad is y.grad is None


@pytest.mark.parametrize("first,drop,end_power,expected", [
    (None,None,8,(False,False,False,False)),
    (15,None,8,(False,False,False,False)),
    (5,7,8,(True,False,True,False)),
    (5,None,11,(True,True,False,False)),
    (5,None,10,(True,True,False,False)),
    (5,None,8,(True,True,False,True)),
])
def test_after_first_service(first,drop,end_power,expected):
    path=[1. if first is None or j<first or j==drop else 1e-4 for j in range(16)]
    r=dict(first_service=first,path=path,diss_t=[10.]*15+[end_power],diss=end_power,
           blind_path=[1.]*16,ok=path[-1]<=1e-4)
    post(r)
    assert tuple(r[k] for k in ("available","stable","reopened","continued"))==expected
    assert r["restored_by_signal"]==int(r["ok"])

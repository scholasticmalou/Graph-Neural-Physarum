"""Deterministic weighted neighbor sum for frozen CDU channel weights."""
from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from cdu_accel import accelerated,p


@triton.jit
def _ordered_sum(X, V, SRC, W, PTR, WIDTH:tl.constexpr, BLOCK:tl.constexpr):
    i=tl.program_id(0)
    col=tl.arange(0,BLOCK)
    start=tl.load(PTR+i)
    end=tl.load(PTR+i+1)
    acc=tl.full((BLOCK,),0.,tl.float32)
    for k in range(start,end):
        j=tl.load(SRC+k)
        w=tl.load(W+k)
        x=tl.load(X+j*WIDTH+col,mask=col<WIDTH,other=0.)
        acc=acc+x*w
    tl.store(V+i*WIDTH+col,acc,mask=col<WIDTH)


def apply_sum(x,indices):
    assert x.ndim==2 and x.dtype==torch.float32 and x.is_cuda
    x=x.contiguous()
    n,d=x.shape
    v=torch.empty_like(x)
    assert indices[2].numel()==n+1
    # Match eager multiply then scatter, including the separate FP32 roundings.
    _ordered_sum[(n,)](x,v,*indices,WIDTH=d,BLOCK=triton.next_power_of_2(d),
                       num_warps=1 if d<=32 else 4,enable_fp_fusion=False)
    return v


class NeighborSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,forward,reverse):
        ctx.save_for_backward(*reverse)
        return apply_sum(x,forward)

    @staticmethod
    def backward(ctx,grad):
        return apply_sum(grad,ctx.saved_tensors),None,None


def index(source,dest,w,n):
    order=torch.argsort(dest,stable=True)
    cuts=torch.searchsorted(dest[order],torch.arange(n+1,device=dest.device))
    return source[order].int(),w[order],cuts.int()


@contextmanager
def ordered():
    last=None
    def propagate(layer,edge_index,x,edge_weight,**kwargs):
        nonlocal last
        assert not layer.normalize and layer.flow=="source_to_target" and not kwargs
        assert not edge_weight.requires_grad and edge_weight.dtype==torch.float32
        assert edge_weight.ndim==1 and edge_index.shape==(2,edge_weight.numel())
        if last is None or edge_index is not last[0] or edge_weight is not last[1]:
            a,b=edge_index
            last=(edge_index,edge_weight,index(a,b,edge_weight,len(x)),index(b,a,edge_weight,len(x)))
        return NeighborSum.apply(x,last[2],last[3])

    with accelerated("graph"),patch.object(p.gnn.TAGConv,"propagate",propagate):
        yield

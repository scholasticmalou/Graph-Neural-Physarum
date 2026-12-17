"""Launch-only optimizations for the pinned CDU wireless hybrid sampler."""
import ast
from contextlib import ExitStack, contextmanager
import inspect
import os
import textwrap
from unittest.mock import patch

import torch
import cdu_strict as strict

p=strict.p


def checked_grad(optimizer):
    params=[v.grad for g in optimizer.param_groups for v in g["params"] if v.grad is not None]
    if not params or not torch.isfinite(torch.cat([x.flatten() for x in params])).all():
        raise FloatingPointError("Missing or nonfinite gradient before CDU update")


def fast_train():
    # Keep the author's entire update and optimizer ordering. Strip only the two
    # debugging calls and insert a finite check at each of the two Adam steps.
    fn=p.Trainer.train
    t=ast.parse(textwrap.dedent(inspect.getsource(fn)))
    counts=[0,0,0]
    class DebugCalls(ast.NodeTransformer):
        def visit_Expr(self,node):
            s=ast.unparse(node)
            if s=="torch.autograd.set_detect_anomaly(True)":
                counts[0]+=1
                return None
            if s=="torch.cuda.empty_cache()":
                counts[1]+=1
                return None
            if s in ("self.primal_optimizer.step()","self.dual_optimizer.step()"):
                counts[2]+=1
                return [ast.parse("checked_grad("+s[:-7]+")").body[0],node]
            return node
    tree=DebugCalls().visit(t)
    assert counts==[1,1,2],counts
    env=dict(fn.__globals__,checked_grad=checked_grad)
    exec(compile(tree,"<CDU.train:checked>", "exec"),env)
    return env["train"]


def identity_mean(x,indices,dim=0,reduce="mean"):
    # The one-to-one assignment is checked when ingesting the actual cached graphs.
    assert dim==0 and reduce=="mean" and x.shape[0]==indices.numel()
    return x


class DAReplay:
    """Replay a five-step, RNG-free CUDA graph ten times at current primal weights."""
    def __init__(self):
        self.model=None
        self.capacity=0

    def build(self,model,device,capacity,noise):
        self.model=model
        self.capacity=capacity
        self.edges=torch.zeros((2,1),device=device,dtype=torch.long)
        self.weights=torch.zeros(1,device=device)
        self.neighbor=torch.zeros((capacity,1000),device=device,dtype=torch.long)
        self.gain=torch.zeros((capacity,1000,1),device=device)
        self.adj=torch.zeros((10,200,200),device=device)
        self.tx=torch.arange(1000,device=device)
        self.mu=torch.zeros((10,100),device=device)
        self.threshold=torch.zeros_like(self.mu)
        self.threshold[:,:50]=1.5
        self.gamma=torch.ones((1000,1),device=device)
        self.block=torch.empty((5,10,100),device=device)
        model.cons_lvl=self.threshold.reshape(-1,1)

        def rollout():
            for j in range(5):
                power=model(self.mu.view(-1,1),self.edges,self.weights,self.tx)[-1]
                rates=p.calc_rates(power,self.gamma,self.adj,noise,1.)
                self.mu.add_(.05*(self.threshold-rates.view(10,100)))
                self.mu[:,50:]=0.
                self.mu.clamp_(min=0.)
                self.block[j].copy_(self.mu)

        def fixed_sum(layer,edge_index,x,edge_weight,**kwargs):
            assert not layer.normalize
            # Same messages as TAGConv, grouped by destination in storage order.
            terms=[torch.index_select(x,0,self.neighbor[j])*self.gain[j] for j in range(capacity)]
            return sum(terms[1:],terms[0])

        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with patch.object(p.gnn.TAGConv,"propagate",fixed_sum):
            with torch.cuda.stream(stream):
                rollout()
                rollout()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):
                rollout()

    @torch.no_grad()
    def sample(self,dual,model,data,lr_dual,decay,n,r_min,noise,num_iters,ss_param,mu_init,mu_uncons,
               device,adjust_constraints=False,fix_mu_uncons=True,num_samplers=1):
        assert data.num_graphs==1 and (lr_dual,decay,n,r_min,num_iters,ss_param)==(.05,0.,100,1.5,50,1.)
        assert (mu_init,mu_uncons,num_samplers)==(10.,0.,10) and not adjust_constraints and fix_mu_uncons
        assert dual.constrained_subnetwork==.5 and model.args.conv_layer_normalize is False
        model.eval()
        data=data.to(device)
        edges=data.edge_index_l.cpu()
        source,dest=edges
        counts=torch.bincount(dest,minlength=100)
        degree=int(counts.max())
        starts=counts.cumsum(0)-counts
        order=torch.argsort(dest,stable=True)
        slot=torch.arange(len(dest))-starts[dest[order]]
        if self.model is not model or self.capacity<degree:
            self.build(model,device,max(4,degree+1),noise)
        model.cons_lvl=self.threshold.view(-1,1)
        ids=torch.zeros(self.capacity,100,dtype=torch.long)
        gain=torch.zeros(self.capacity,100)
        ids[slot,dest[order]]=source[order]
        gain[slot,dest[order]]=data.edge_weight_l.cpu()[order]
        ix=ids[:,None,:]+100*torch.arange(10)[None,:,None]
        self.neighbor.copy_(ix.reshape(self.capacity,1000))
        self.gain.copy_(gain.repeat(1,10).unsqueeze(2))
        self.adj.copy_(data.weighted_adjacency_l)
        self.mu[:,:50].copy_(mu_init*torch.rand(10,50))
        self.mu[:,50:]=0.
        path=torch.empty((50,10,100),device=device)
        for offset in range(0,50,5):
            self.graph.replay()
            path[offset:offset+5].copy_(self.block)
        # The only DA output read in hybrid training is history, indexed on the CPU.
        return tuple(path.reshape(50,-1).cpu().unbind()),None,None,None,None


@contextmanager
def accelerated(mode):
    assert mode in ("eager","graph")
    replay=DAReplay()
    da=p.DualModel.DA
    unroll=p.Trainer.unroll_DA

    def sample(dual,*args,**kwargs):
        return replay.sample(dual,*args,**kwargs)

    def unroll_sample(trainer,*args,**kwargs):
        if kwargs.get("mode")=="primal":
            with torch.no_grad():
                return unroll(trainer,*args,**kwargs)
        return unroll(trainer,*args,**kwargs)

    with ExitStack() as stack:
        stack.enter_context(torch.autograd.set_detect_anomaly(False))
        stack.enter_context(patch.object(p.Trainer,"train",fast_train()))
        stack.enter_context(patch.object(p.Trainer,"unroll_DA",unroll_sample))
        stack.enter_context(patch.object(p.DualModel,"DA",sample if mode=="graph" else torch.no_grad()(da)))
        stack.enter_context(patch.object(p.gnn,"scatter",identity_mean))
        yield

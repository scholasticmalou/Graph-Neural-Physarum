"""Scenario-wise service signals along the passive hydraulic flow DAG."""
import torch
from torch import nn


ARMS = ('control', 'local', 'up', 'both')


def route(source, flow, head, edges, valid, users, *, downstream):
    """Batch the DAG recursion in topological order as a unit triangular system."""
    n = head.size(-1)
    u,v = (end[:,None].expand_as(flow) for end in edges.unbind(1))
    positive = flow > 0
    up,down = torch.where(positive,u,v),torch.where(positive,v,u)
    live = valid[:,None] & (flow != 0) & (head.gather(2,up) > head.gather(2,down))
    send,recv = (up,down) if downstream else (down,up)
    magnitude = flow.abs().masked_fill(~live,0.)
    total = torch.zeros_like(head).scatter_add(2,send,magnitude)
    weight = magnitude / total.masked_fill(total==0,1.).gather(2,send)
    weight = weight * users[:,None].expand_as(head).gather(2,send)
    order = head.argsort(dim=2,descending=downstream)
    rank = order.argsort(dim=2)
    idx = rank.gather(2,recv)*n + rank.gather(2,send)
    # At a reservoir the signal may arrive, but is never forwarded. Parallel
    # pipes share a matrix entry and retain individual edge weights below.
    matrix = head.new_zeros((*head.shape[:2],n*n)).scatter_add(2,idx,-weight)
    rhs = source.gather(2,order).unsqueeze(-1)
    arrival = torch.linalg.solve_triangular(matrix.unflatten(-1,(n,n)),rhs,
                                            upper=False,unitriangular=True).squeeze(-1)
    return weight * arrival.gather(2,rank.gather(2,send))


def signals(state, topology, arm):
    head,flow,margin = state
    gap = (.02-margin).relu().masked_fill(~topology.free[:,None],0.)
    source = gap/torch.hypot(gap,gap.new_full((),.02))
    local = source.amax(1) if arm!='control' else torch.zeros_like(source[:,0])
    pipe = torch.zeros_like(flow[:,0])
    slots = []
    for downstream,active in ((False,arm in ('up','both')), (True,arm=='both')):
        slot = pipe
        if active:
            sent = route(source,flow,head,topology.edge_index,topology.edge_mask,
                         topology.free,downstream=downstream).amax(1)
            slot = sent/(1+sent)
        slots.append(slot)
    return local[...,None], torch.stack(slots,-1)


class ServicePaths(nn.Module):
    def __init__(self, arm, width):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.node = nn.Parameter(torch.zeros(width,1))
        self.edge = nn.Parameter(torch.zeros(width,2))

    def forward(self, state, topology):
        if state is None:
            raise ValueError('Service paths require the full-load hydraulic state')
        node,edge = signals(state,topology,self.arm)
        return (nn.functional.linear(node.to(self.node),self.node),
                nn.functional.linear(edge.to(self.edge),self.edge))

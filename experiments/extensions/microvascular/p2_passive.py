"""A topology certificate for structurally zero-flow, passive one-port blocks."""
from collections import deque
from contextlib import contextmanager
from functools import lru_cache

import networkx as nx
import torch


@lru_cache(maxsize=512)
def certified_edges(nodes, edges, terminals):
    """Return a bit per edge. All edges must have strictly positive conductance.

    The incidence forest joins vertex nodes to their biconnected blocks.
    Pruning non-terminal leaves leaves exactly the terminal-to-terminal paths.
    """
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)
    anchors = set(terminals)
    if len(graph) != len(nodes) or not anchors.issubset(nodes):
        raise ValueError("Edge or terminal outside the active node set")
    if any(not anchors.intersection(c) for c in nx.connected_components(graph)):
        raise ValueError("Uncontrolled component")
    owner = {}
    adj = {i: set() for i in nodes}
    for k, block in enumerate(nx.biconnected_component_edges(graph)):
        uid = ("block", k)
        adj[uid] = set()
        for u, v in block:
            adj[uid].update((u, v))
            adj[u].add(uid)
            adj[v].add(uid)
            owner[min(u, v), max(u, v)] = uid
    leaves = deque(k for k in adj if k not in anchors and len(adj[k]) <= 1)
    while leaves:
        leaf = leaves.popleft()
        for parent in adj.pop(leaf):
            adj[parent].remove(leaf)
            if parent not in anchors and len(adj[parent]) == 1:
                leaves.append(parent)
    return tuple(u == v or owner[min(u, v), max(u, v)] not in adj for u, v in edges)


def passive_mask(g):
    """Rebuild on changes to topology, fixed pressures, or support of injections."""
    boundary = g.fixed_mask | (g.node_inflow != 0)
    if (boundary & ~g.node_mask).any() or not g.fixed_mask.any(1).all():
        raise ValueError("Invalid boundary data")
    em = g.edge_mask.detach().cpu()
    ends = g.edge_index.detach().cpu().transpose(1, 2)
    keep = torch.zeros_like(em)
    for j, (live, nm, term) in enumerate(zip(em, g.node_mask.cpu(), boundary.cpu())):
        ids = tuple(nm.nonzero().flatten().tolist())
        ed = tuple(map(tuple, ends[j, live].tolist()))
        bc = tuple(term.nonzero().flatten().tolist())
        keep[j, live] = torch.tensor(certified_edges(ids, ed, bc), dtype=torch.bool)
    return keep.to(g.edge_mask.device)


def routed_state(state, mask):
    p, q, margin, cap = state
    if mask.shape != q.shape:
        raise ValueError("Invalid passive block mask")
    return p, q.masked_fill(mask, 0.), margin, cap


@contextmanager
def certified_path_inputs(model, mask):
    """Scope the correction to the existing capillary source and route reader."""
    if mask is None or not mask.any():
        yield
        return

    def feed(module, args):
        state, topology = args
        return routed_state(state, mask), topology

    handle = model.core.service_paths.register_forward_pre_hook(feed)
    try:
        yield
    finally:
        handle.remove()

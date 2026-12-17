"""X5a. Structural certificate tests, device checks and archived roundoff witness."""
import itertools
import platform
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import networkx as nx
import numpy as np
import torch

import p2_factors_environment as witness
from p2_factors import ARMS, ROOT, Frozen, read, save, sha, signature, ops
from p2_passive import certified_edges, passive_mask, certified_path_inputs, routed_state
from src.genfp_service_paths import route

OUT = ROOT/"archive/micro_passive_20261215"
X4 = ROOT/"archive/micro_factors_20261215"
HERE = Path(__file__).parent


def lock():
    plan = ROOT/"experiments/protocols/GENFP_MICRO_PASSIVE_2026-12-15.md"
    assert sha(plan) == "be4ea64c40067b8e7f0c500b5bcf12fadd8dbc552bba5575b67e1050a6cc63c6"
    assert sha(X4/"sealed.json") == "d81c873e267b371bb082f0fef7448079fe75b2dc2d3447e3b8ecb6e42f3641b1"
    stamp = signature()
    assert read(X4/"sealed.json")["stamp"]["gate"]["stamp"]["inputs"] == stamp
    return dict(plan=sha(plan), seal=sha(X4/"sealed.json"), data=stamp, code={
        p:sha(HERE/p) for p in ("p2_passive.py","p2_passive_gate.py","p2_factors_environment.py",
        "p2_factors_admit.py","p2_factors_eval.py")})


def ready():
    result = read(OUT/"gate.json")
    assert result["lock"] == lock() and result["passed"]
    return sha(OUT/"gate.json")


def enumeration():
    cases = graphs = edges = 0
    for graph in nx.graph_atlas_g():
        if not 1 <= len(graph) <= 5 or not nx.is_connected(graph):
            continue
        graphs += 1
        ed = tuple(graph.edges())
        nodes = tuple(graph.nodes())
        paths = {}
        for pair in itertools.combinations(nodes, 2):
            paths[pair] = {frozenset((a,b)) for p in nx.all_simple_paths(graph,*pair)
                           for a,b in zip(p,p[1:])}
        for r in range(1,len(nodes)+1):
            for bc in itertools.combinations(nodes,r):
                live = set().union(*(paths[p] for p in itertools.combinations(bc,2)))
                expected = tuple(frozenset(e) not in live for e in ed)
                assert expected == certified_edges(nodes, ed, bc)
                cases += 1
                edges += len(ed)
    assert certified_edges((0,1,2,3),((0,1),(1,0),(1,2),(2,3),(1,3),(1,1)),(0,1)) == (
            False,False,True,True,True,True)
    assert certified_edges((0,1,2,3),((0,1),(2,3)),(0,2,3)) == (True,False)
    try:
        certified_edges((0,1,2,3),((0,1),(2,3)),(0,))
    except ValueError:
        pass
    else:
        raise AssertionError("uncontrolled component")
    return dict(graphs=graphs,boundary_cases=cases,edge_cases=edges)


def devices(device):
    def ar(a,dtype=torch.float64):
        return torch.tensor(a,dtype=dtype,device=device)
    # Main line 0-1-2; a pendant cycle 1-3-4-1; the last entry is padding.
    ends = ar([[[0,1,1,3,4,0],[1,2,3,4,1,0]]],torch.long)
    fixed = ar([[1,0,1,0,0,0]],torch.bool)
    edge = ar([[1,1,1,1,1,0]],torch.bool)
    nm = edge.clone()
    inj = ar([[0.,0.,0.,0.,0.,0.]])
    g = SimpleNamespace(fixed_mask=fixed, node_inflow=inj, node_mask=nm,
                        edge_mask=edge, edge_index=ends)
    cert = passive_mask(g)
    assert cert.tolist() == [[False,False,True,True,True,False]]
    inj[0,4] = -1.e-24
    assert not passive_mask(g).any()
    inj.zero_()
    fixed[0,3] = True
    assert not passive_mask(g).any()
    fixed[0,3] = False
    assert torch.equal(passive_mask(g),cert)
    h = ar([[[2.,1.,0.,1.-1.e-15,1.-1.e-15,0.]]])
    q = ar([[2.e-24,1.e-24,1.e-15,0.,-1.e-15,0.]]).requires_grad_()
    cap = ar([[0,0,1,0,0,0]],torch.bool)
    margin = ar([[0.,0.,-1.,0.,0.,0.]])
    data = routed_state((h,q,margin,cap),cert)
    assert data[2] is margin and data[3] is cap and data[1][0,2] == 0
    assert q[0,2] > 0
    source = ar([[[0.,1.,0.,0.,0.,0.]]])
    for down in (False,True):
        def send(z, pos, ei, em, src, free):
            return route(src,z[:,None],pos,ei,em,free,downstream=down)
        clean = send(data[1],h,ends,edge,source,nm&~fixed)
        assert clean[0,0,int(down)] == 1. and clean.sum() == 1.
        rev = send(-data[1],h,ends.flip(1),edge,source,nm&~fixed)
        assert torch.equal(rev,clean)
        idx = ar([3,1,4,2,0,5],torch.long)
        perm = ar([1,4,3,0,2,5],torch.long)
        pe = perm[ends[:,:,idx]]
        inv = perm.argsort()
        other = SimpleNamespace(fixed_mask=fixed[:,inv],node_inflow=inj[:,inv],node_mask=nm[:,inv],
                                edge_mask=edge[:,idx],edge_index=pe)
        assert torch.equal(passive_mask(other),cert[:,idx])
        pred = send(data[1][:,idx],h[:,:,inv],pe,edge[:,idx],source[:,:,inv],(nm&~fixed)[:,inv])
        assert torch.equal(pred,clean[:,:,idx])
        grad = torch.autograd.grad(clean.sum(),q,retain_graph=True)[0]
        assert torch.isfinite(grad).all() and not grad[cert].any()
    # Live fork: reject accidental detachment or masking of a true branch.
    z = ar([[3.,1.,2.,0.,0.,0.]]).requires_grad_()
    q1 = routed_state((h,z,margin,cap),cert&False)[1]
    w = send(q1,h,ends,edge,source,nm&~fixed)
    derivative = torch.autograd.grad(w[0,0,1],z)[0]
    torch.testing.assert_close(derivative[0,1:3],ar([2/9,-1/9]),rtol=1.e-12,atol=1.e-13)
    return dict(device=device, fork=derivative.tolist(), tiny=float(clean.detach().sum()))


def audit_witness(seed):
    m = Frozen(seed)
    g,occ,keys = next(witness.census(seed))
    j = next(j for j,k in enumerate(keys) if (k["graph"],k["edge"],k["side"]) == (0,7,"N"))
    mask = passive_mask(g)
    assert mask[j].nonzero().flatten().tolist() == [5,6,11,26]
    raw = witness.cycle(seed)
    with patch.object(witness,"Frozen",lambda _:m), certified_path_inputs(m,mask):
        clean = witness.cycle(seed)
    assert not m.core.service_paths._forward_pre_hooks
    assert max(v["signal"] for v in raw["numerics"]) > .01
    assert max(v["signal"] for v in clean["numerics"]) == 0.
    assert max(v["move"] for v in clean["numerics"]) <= 1.e-10
    return dict(seed=seed,raw=raw,clean=clean)


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    assert not (OUT/"gate.json").exists()
    info = lock()
    graph = enumeration()
    print(graph,flush=True)
    devices0 = [devices(d) for d in ("cpu","cuda")]
    cases = [audit_witness(s) for s in (0,1)]
    print([(x["seed"],*(max(v["move"] for v in x[k]["numerics"]) for k in ("raw","clean"))) for x in cases])
    save(OUT/"gate.json",dict(lock=info,passed=True,enumeration=graph,devices=devices0,witness=cases,
            hardware=dict(cpu=platform.processor(),gpu=torch.cuda.get_device_name(0),os=platform.system(),
                python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,nx=nx.__version__)))

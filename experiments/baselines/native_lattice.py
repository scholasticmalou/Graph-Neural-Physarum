"""Bohn-Magnasco single source problem in its native conductance coordinates."""
from pathlib import Path
import csv
import json
import math
from time import perf_counter

import networkx as nx
import numpy as np
from scipy import sparse as sp
import torch

from experiments.transport_adapters import Linear
from experiments.unification.replay_release import load,design,Task
from experiments.baselines.eval_external import HASHES,sha
from src.material_coordinates import MaterialCoordinates
from src.physical_observables import PreparedTopology

FLOOR_MASS = 1.e-100


def lattice(r):
    pts = [(x,y) for x in range(-r,r+1) for y in range(-r,r+1) if abs(x+y)<=r]
    ids = {p:i for i,p in enumerate(pts)}
    assert len(ids)==3*r*(r+1)+1 and pts[0]==(-r,0)
    edges = np.array([(i,ids[x+a,y+b]) for (x,y),i in ids.items()
                      for a,b in ((1,0),(0,1),(1,-1)) if (x+a,y+b) in ids])
    assert len(edges)==3*r*(3*r+1)
    n = len(pts)
    A = np.eye(n)[edges[:,0]]-np.eye(n)[edges[:,1]]
    j = np.full(n,-1./(n-1))
    j[0] = 1.
    dist = nx.single_source_shortest_path_length(nx.Graph(edges.tolist()),0)
    assert max(dist.values())==2*r
    return edges,A,j,(sum(dist.values())/(n-1))**2/len(edges)


def equilibrate(A,j,k):
    """Independent reduced system; no division by zero-conductance edges."""
    u,v = np.argmax(A,1),np.argmin(A,1)
    mat = np.zeros((len(j),len(j)))
    mat[u,v] = -k
    mat[v,u] = -k
    np.fill_diagonal(mat,-mat.sum(1))
    p = np.r_[0.,np.linalg.solve(mat[1:,1:],j[1:])]
    drop = p[u]-p[v]
    q = k*drop
    value = float(q@drop)
    residual = float(abs(A.T@q-j).max())
    if residual>1.e-8 or not np.isclose(p@j,value,atol=1.e-9,rtol=1.e-8) or not value>0:
        raise ArithmeticError("Uncertified physical state")
    return value,q,residual


def bm_update(q,gamma):
    share = abs(q)**(2.*gamma/(gamma+1.))
    return (len(q)*share/share.sum())**(1./gamma)


def conic(A,j,gamma):
    import clarabel as cl
    from scipy.sparse import csc_matrix
    assert gamma in (1.,2.) and cl.__version__=="0.10.0"
    e = len(A)
    # Variables q,k,t. For each edge the slack is (k+t, 2q, t-k).
    I = sp.eye(e,format="csc")
    Z = sp.csc_matrix((e,e))
    eq = sp.hstack([A[:,1:].T,sp.csc_matrix((len(j)-1,2*e))])
    cone = sp.bmat([[Z,-I,-I],[-2*I,Z,Z],[Z,I,-I]],format="csr")
    blocks = [eq,cone[np.arange(3*e).reshape(3,e).T.ravel()]]
    types = [cl.ZeroConeT(len(j)-1)]+[cl.SecondOrderConeT(3) for _ in range(e)]
    rhs = np.r_[j[1:],np.zeros(3*e)]
    if gamma==1.:
        blocks.append(csc_matrix(np.r_[np.zeros(e),np.ones(e),np.zeros(e)][None]))
        types.append(cl.ZeroConeT(1))
        rhs = np.r_[rhs,e]
    else:
        blocks.extend([csc_matrix((1,3*e)),sp.hstack([Z,-I,Z])])
        types.append(cl.SecondOrderConeT(e+1))
        rhs = np.r_[rhs,math.sqrt(e),np.zeros(e)]
    cfg = cl.DefaultSettings()
    cfg.verbose = False
    cfg.tol_feas=cfg.tol_gap_rel=cfg.tol_gap_abs=1.e-10
    z = cl.DefaultSolver(csc_matrix((3*e,3*e)),np.r_[np.zeros(2*e),np.ones(e)],
                         sp.vstack(blocks,format="csc"),rhs,types,cfg).solve()
    q,k,t = np.split(np.array(z.x),3)
    errors = dict(balance=float(abs(A.T@q-j).max()),budget=float(abs((k**gamma).sum()-e)/e),
                  cone=float((np.hypot(2*q,t-k)-t-k).max()),duality=abs(z.obj_val-z.obj_val_dual))
    assert str(z.status) in ("Solved","AlmostSolved") and max(errors.values())<1.e-6,errors
    return dict(status=str(z.status),cost=z.obj_val,**errors)


def policy_input(edges,j,starts,gamma):
    b,e = starts.shape
    edge_mask = torch.ones(b,e,dtype=torch.bool)
    nm = torch.ones(b,len(j),dtype=torch.bool)
    fixed = torch.zeros_like(nm)
    fixed[:,0] = True
    topo = PreparedTopology(torch.tensor(edges.T).repeat(b,1,1),edge_mask,nm,fixed,~edge_mask)
    chart = MaterialCoordinates(torch.ones(b,e,dtype=torch.double),torch.full((b,),float(e),dtype=torch.double),
                                edge_mask,gamma,FLOOR_MASS**(1./gamma))
    # Exact correspondence x = k^gamma / |E|, without an added per-edge cap.
    x = torch.from_numpy(starts**gamma/e)
    chart.require_feasible(x)
    loads = torch.from_numpy(j).repeat(b,1)
    return Linear(chart,x,topo,torch.zeros_like(loads),loads)


def run(out):
    torch.set_num_threads(1)
    out.mkdir(exist_ok=False)
    for seed,h in enumerate(HASHES):
        assert sha(Path("models")/f"genfp_shared_seed{seed}.pt")==h
    rows,values,proof,bills = [],{},[],[]
    for radius in (2,4,7):
        edges,A,j,bound = lattice(radius)
        e = len(edges)
        homogeneous = equilibrate(A,j,np.ones(e))[0]
        raw = np.vstack([np.ones((1,e)),np.exp(.25*np.random.default_rng(17162000+radius).normal(size=(8,e)))])
        for gamma in (.5,1.,2.):
            label = f"r{radius}_g{gamma}"
            ref = conic(A,j,gamma) if gamma>=1 else None
            if gamma==1:
                assert abs(ref["cost"]-bound)<1.e-7
            proof.append(dict(label=label,source=0,n=len(j),e=e,homogeneous=homogeneous,
                              analytical=bound if gamma==1 else None,cone=ref))
            starts = raw/(raw**gamma).mean(1,keepdims=True)**(1./gamma)
            adapter = policy_input(edges,j,starts,gamma)
            for seed in (0,1,"BM"):
                solver = "BM" if seed=="BM" else f"GenFP{seed}"
                if seed!="BM":
                    net = load(Path("models"),seed,"cpu")
                    tick = perf_counter()
                    output = design(net,adapter,Task())
                    bills.append(dict(label=label,solver=solver,seconds=perf_counter()-tick,**output.calls))
                    designs = (output.shares.numpy()*e)**(1./gamma)
                for i,k0 in enumerate(starts):
                    key = f"{label}/{solver}/{i}"
                    k = k0
                    costs,states,residual = [],[],0.
                    tick = perf_counter()
                    for step in range(201 if seed=="BM" else 16):
                        if seed!="BM":
                            k = designs[step,i]
                        assert np.min(k)>=0 and abs((k**gamma).sum()-e)<1.e-8
                        value,q,err = equilibrate(A,j,k)
                        residual = max(residual,err)
                        if seed!="BM":
                            assert np.isclose(value,float(output.cost[step,i]),atol=1.e-9,rtol=1.e-8)
                        elif step:
                            assert value<=costs[-1]+1.e-8
                        if ref:
                            assert value>=ref["cost"]-1.e-7
                        costs.append(value)
                        states.append(k)
                        if seed=="BM":
                            if step>=15 and abs(costs[-2]-value)<=1.e-10*costs[-2]:
                                break
                            k = bm_update(q,gamma)
                    if seed=="BM":
                        bills.append(dict(label=label,solver=solver,start=i,seconds=perf_counter()-tick,loaded=len(costs)))
                    np.testing.assert_allclose(states[0],k0,atol=1.e-12,rtol=1.e-12)
                    values[key+"/k"] = np.stack(states[:16])
                    values[key+"/J"] = np.array(costs)
                    final,best = costs[15],min(costs[:16])
                    block = dict(label=label,radius=radius,n=len(j),edges=e,gamma=gamma,start=i,solver=solver,
                                 initial=costs[0],last=final,best=best,best_at=int(np.argmin(costs[:16])),
                                 j_homo=homogeneous,best_ratio=best/homogeneous,last_ratio=final/homogeneous,
                                 native_cost=costs[-1],steps=len(costs)-1,max_residual=residual,
                                 min_mass=float((np.stack(states[:16])**gamma).min()),
                                 gap=best/ref["cost"]-1. if ref else None)
                    if seed!="BM":
                        assert block["min_mass"]>FLOOR_MASS*1.001
                    rows.append(block)
            print(label,"checked",len(rows),flush=True)
    with (out/"lattice.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out/"states.npz",**values)
    (out/"checks.json").write_text(json.dumps(dict(instances=proof,bills=bills,script=sha(Path(__file__)),
        ledger=sha(out/"lattice.csv"),states=sha(out/"states.npz")),indent=2,allow_nan=False))


if __name__=="__main__":
    run(Path("lattice"))

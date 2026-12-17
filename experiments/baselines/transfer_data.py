"""U17: independent split builder for the linear and thermal external baselines."""
import csv
from pathlib import Path
import json

import networkx as nx
import numpy as np
import torch
from scipy.spatial import Delaunay

from experiments.baselines.external_admission import TASKS,select
from experiments.baselines.two_domain_data import Separation
from experiments.extensions.thermal.panel import generate,sha,encode
from experiments.transport_adapters import Linear,Thermal
from src.datasets import generate_delaunay_dataset
from src.determinism import sha256_file
from src.genfp import Task,Goal
from src.genfp_response import Objects
from src.material_coordinates import MaterialCoordinates
from src.physical_observables import PreparedTopology

DIR = Path("panels")
SPEC = Path("experiments/protocols/GENFP_U17_FAIR_2026-12-16.md")
T1 = Path("archive/thermal_data_20261216/output/input_manifest.csv")
EPOCHS = dict(power=16,function=16,heat=8)


def paired(seed):
    n = 24
    pos = np.random.default_rng(seed).random((n,2))
    tri = Delaunay(pos).simplices
    edges = np.unique(np.sort(np.column_stack((tri.ravel(),np.roll(tri,1,axis=1).ravel())),axis=1),axis=0)
    length = np.linalg.norm(pos[edges[:,0]]-pos[edges[:,1]],axis=1)
    anchors = [int(pos[:,0].argmin()),int(pos[:,0].argmax())]
    other = np.delete(np.arange(n),anchors)
    sources = np.random.default_rng(seed+50000).permutation(other)[:3]
    possible = np.setdiff1d(other,sources)
    sensor = int(possible[np.linalg.norm(pos[possible]-pos[sources[2]],axis=1).argmin()])
    j = torch.zeros(n,dtype=torch.double)
    j[sources] = torch.tensor([9.,6.,3.],dtype=torch.double)
    return dict(edges=torch.from_numpy(edges).T,lengths=torch.from_numpy(length/length.mean()),
                anchors=anchors,loads=j,sensor=sensor)


def power(count,seed):
    g = generate_delaunay_dataset(count,24,24,num_scenarios=2,seed=seed,dtype=torch.double)
    return [dict(edges=g.edge_index[i,:,m].clone(),lengths=g.lengths[i,m]) for i,m in enumerate(g.edge_mask)]


def linear(items,gamma=1.,guard=False,weights=None):
    b = len(items)
    e = max(len(v["lengths"]) for v in items)
    edges = torch.zeros(b,2,e,dtype=torch.long)
    length = torch.ones(b,e,dtype=torch.double)
    em = torch.zeros(b,e,dtype=torch.bool)
    for i,v in enumerate(items):
        n = len(v["lengths"])
        length[i,:n] = v["lengths"]
        em[i,:n] = True
        edges[i,:,:n] = v["edges"]
    co = MaterialCoordinates(length,(length*em).sum(1),em,gamma,*((.2,3.) if weights is not None else (.25,2.)))
    x = co.to_shares(torch.ones_like(length))
    nm = torch.ones(b,24,dtype=torch.bool)
    fixed = torch.zeros_like(nm)
    base = torch.zeros(b,24,dtype=torch.double)
    def top():
        return PreparedTopology(edges,em,nm,fixed.clone(),torch.zeros_like(em))
    if weights is None:
        fixed[:,:4] = True
        base[:,:2] = 1.
        orig = Linear(co,x,top(),base.clone(),torch.zeros_like(base))
        q = orig.observe(x,reference=False).equilibrium.state.q
        loads = (orig.top.full_incidence(x.dtype).mT@q[...,None]).squeeze(-1)
        loads[:,4:] = 0.
        fixed[:,1:3] = False
        base[:,1] = 0.
        ds = Linear(co,x,top(),base,loads)
        torch.testing.assert_close(ds.observe(x,reference=False).equilibrium.state.q,q,atol=1.e-9,rtol=1.e-9)
        return ds,Task()
    loads = torch.stack([v["loads"] for v in items])
    mask = torch.zeros_like(nm)
    for i,v in enumerate(items):
        fixed[i,v["anchors"]] = True
        base[i,v["anchors"][1]] = 10.
        mask[i,v["sensor"]] = guard
    ds = Linear(co,x,top(),base,loads,nodal=loads/loads.sum(1,True)/10)
    p = ds.observe(x,reference=False).equilibrium.state.p
    ds.service = Objects(False,mask,p+.2,torch.full_like(base,10.),-1.,1.e-6)
    return ds,Task(Goal.MIXED,torch.tensor(weights,dtype=x.dtype))


def thermal_inputs(rows,split):
    bag = {}
    excluded = []
    wanted = {(int(r["seed"]),r["condition_id"]):r for r in rows if r["split"]==split}
    for seed in sorted(set(k for k,_ in wanted)):
        choices = []
        for wl,name,data,net in generate(seed,24):
            row = wanted[seed,name]
            assert row["wl"]==wl and row["sha256"]==sha(encode(data))
            weak = net.heat.index(6.)
            neighbors = [(l,v if u==weak else u) for (u,v),l in zip(net.edges,net.lengths)
                         if u==weak or v==weak]
            good = [(l,v) for l,v in neighbors if not net.fixed[v] and not net.heat[v]]
            if not good:
                continue
            sensor = min(good)[1]
            for factor in (1.,2.):
                choices.append(dict(edges=tuple(tuple(map(int,e)) for e in net.edges),
                   lengths=tuple(map(float,net.lengths)),heat=tuple(float(factor*v) for v in net.heat),
                   fixed=tuple(map(float,net.fixed)),area=tuple(map(float,net.area)),ambient=float(net.ambient),
                   limit=tuple(305. if j==sensor else float(l) for j,l in enumerate(net.limit)),
                   budget=float(net.budget),minimum=.2,maximum=3.))
        if not choices:
            excluded.append(seed)
        else:
            assert len(choices)==8
            bag[seed] = choices
    return list(bag.values()),excluded


def thermal(raw):
    from experiments.extensions.thermal.thermal_physics import ThermalNetwork
    net = ThermalNetwork(**raw)
    x = torch.tensor([net.lengths],dtype=torch.double)/net.budget
    return Thermal(net,x),Task(Goal.TEMPERATURE)


def batches(kind,items,epoch,seed):
    order = torch.randperm(len(items),generator=torch.Generator().manual_seed(171600+epoch+seed*1000)).tolist()
    if kind=="heat":
        for i in order:
            yield thermal(items[i][(i+epoch)%8])
    elif kind=="power":
        for i in range(0,len(items),8):
            sample = [items[j] for j in order[i:i+8]]
            for gamma in (.5,1.5):
                yield linear(sample,gamma)
    else:
        for flag in (0,1):
            ids = [j for j in order if (epoch+j)%2==flag]
            for i in range(0,len(ids),8):
                v = [items[j] for j in ids[i:i+8]]
                yield linear(v*2,guard=bool(flag),weights=[1.]*len(v)+[0.]*len(v))


def graph(edges,lengths):
    h = nx.Graph()
    for (u,v),length in zip(edges,lengths,strict=True):
        h.add_edge(int(u),int(v),length=round(float(length),8))
    return h


def suite(kind,split):
    name = kind+"_"+split
    manifest = json.loads((DIR/"seal.json").read_bytes())
    path = DIR/(name+".pt")
    assert sha256_file(path)==manifest["panels"][name]["sha256"]
    return torch.load(path,weights_only=True,map_location="cpu")


def prepare():
    torch.set_num_threads(1)
    select()
    assert sha256_file(T1)=="5c369dc70f1b256c81721e2bc6ffe5ccc8c9886cb9322681eae14a308648811a"
    with T1.open() as f:
        rows = list(csv.DictReader(f))
    public = torch.load(TASKS/"public/tasks.pt",map_location="cpu",weights_only=True)
    DIR.mkdir(exist_ok=False)
    seal = {}
    for kind in EPOCHS:
        source = dict(power="elec",function="paired",heat="heat")[kind]
        check = Separation()
        for pack in public.values():
            if pack["kind"]!=source:
                continue
            for sample in pack["blocks"].values():
                v = sample["inputs"]
                if kind=="heat":
                    net = v["network"]
                    check.add("public",graph(net["edges"],net["lengths"]))
                else:
                    for ix,mask in enumerate(v["chart"]["edge_mask"]):
                        check.add("public",graph(v["topology"]["edge_index"][ix,:,mask].T.tolist(),
                                                 v["chart"]["lengths"][ix,mask]))
        public_count = len(check.keys)
        assert public_count==(24 if kind=="heat" else 64)
        for train in (True,False):
            split = "train" if train else "valid"
            name = kind+"_"+split
            missing = []
            if kind=="heat":
                items,missing = thermal_inputs(rows,split)
                graphs = [graph(c[0]["edges"],c[0]["lengths"]) for c in items]
            else:
                count = 64 if train else 16
                start = 816000 if train else 816100
                items = power(count,17161001 if train else 17161002) if kind=="power" else [
                    paired(start+i) for i in range(count)]
                graphs = [graph(c["edges"].T.tolist(),c["lengths"]) for c in items]
            ids = [check.add(name,h) for h in graphs]
            path = DIR/(name+".pt")
            torch.save(items,path)
            seal[name] = dict(sha256=sha256_file(path),ids=ids,excluded=missing,graphs=len(ids),public=public_count)
            print(name,len(ids),missing,flush=True)
    data = dict(protocol=sha256_file(SPEC),script=sha256_file(Path(__file__)),panels=seal,
                inputs=sha256_file(T1),public=sha256_file(TASKS/"public/tasks.pt"))
    (DIR/"seal.json").write_text(json.dumps(data,indent=2))
    print(sha256_file(DIR/"seal.json"))


if __name__=="__main__":
    prepare()

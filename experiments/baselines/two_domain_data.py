"""U16-C split construction, one-time public inputs only."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys

import networkx as nx
import numpy as np
import torch

from experiments.baselines.external_admission import select, TASKS
from experiments.extensions.microvascular import microvascular_physics as mv
from experiments.transport_adapters import Water,Microvascular
from src import hanoi_hydraulics as hw
from src.determinism import sha256_file as sha
from src.genfp import Task
from src.material_coordinates import MaterialCoordinates

BASE = Path("split")
SPEC = Path("experiments/protocols/GENFP_U16_FIT_2026-12-16.md")


def topology(g,i):
    edges = g.edge_index[i,:,g.edge_mask[i]].T.tolist()
    graph = nx.Graph()
    graph.add_nodes_from(range(int(g.node_mask[i].sum())))
    for e,l in zip(edges,g.lengths[i,g.edge_mask[i]].tolist(),strict=True):
        graph.add_edge(*e,length=round(l,8))
    assert nx.is_connected(graph)
    return graph


def identity(graph):
    data = [(min(i,j),max(i,j),d["length"]) for i,j,d in graph.edges(data=True)]
    return hashlib.sha256(json.dumps(sorted(data)).encode()).hexdigest()


class Separation:
    def __init__(self):
        self.seen = {}
        self.keys = {}

    def add(self,tag,graph):
        key = identity(graph)
        if key in self.keys:
            assert self.keys[key]==tag and tag=="public", (tag,self.keys[key])
            return key
        group = (len(graph),graph.number_of_edges(),tuple(sorted(d for _,d in graph.degree())))
        for other,source in self.seen.get(group,[]):
            if (tag!="public" or source!="public") and nx.is_isomorphic(other,graph):
                raise ValueError(f"Repeated topology: {tag} {source}")
        self.keys[key] = tag
        self.seen.setdefault(group,[]).append((graph,tag))
        return key


def water_group(count,n,seed):
    g = hw.generate_synthetic_water_dataset(count,n,n,num_scenarios=1,seed=seed,dtype=torch.double)
    fixed = g.effective_res_mask().clone()
    heads = fixed.double()*100
    second = []
    for i in range(count):
        dist = nx.single_source_shortest_path_length(topology(g,i),int(g.res_idx[i]))
        j = max(dist,key=lambda k:(dist[k],-k))
        second.append(j)
        fixed[i,j] = True
    g = replace(g,res_mask=fixed,res_heads_node=heads,d_ref=None,
                demands=g.demands.masked_fill(fixed[:,None],0.))
    return dict(batch=asdict(g),second=torch.tensor(second))


def water(data,ids,unequal,factor):
    g = hw.WaterNetworkBatch(**data["batch"]).slice(ids)
    heads = g.effective_res_heads(dtype=torch.double).clone()
    heads[torch.arange(len(ids)),data["second"][ids]] = torch.where(unequal,85.,100.).double()
    g = replace(g,res_heads_node=heads,demands=g.demands*factor[:,None,None])
    co = MaterialCoordinates(g.lengths,g.budget,g.edge_mask,hw.HANOI_COST_GAMMA,hw.HANOI_D_MIN,
                             hw.HANOI_D_MAX,coefficient=hw.HANOI_COST_COEFF)
    lengths = g.lengths*g.edge_mask
    return Water(g,co,lengths/lengths.sum(1,True),head_scale=70.),Task()


def micro_group(g):
    events = mv.select_thrombosis_events(g,top_k_per_graph=3)
    occ = torch.zeros(4,*g.edge_mask.shape,dtype=torch.bool)
    count = torch.zeros(g.batch_size,dtype=torch.long)
    for event in events:
        i,j = event["graph_idx"],event["occluded_edge"]
        count[i] += 1
        occ[count[i],i,j] = True
    assert not (occ&g.capillary_mask[None]).any()
    flow = []
    for o in occ:
        sol = mv.solve_microvascular_flow(g.d_init,g,occluded_edge_mask=o)
        assert torch.equal(~sol["cap_feasible"],o.any(1))
        injection = torch.zeros_like(g.node_inflow)
        u,v = g.edge_index.unbind(1)
        injection.scatter_add_(1,u,sol["Q"]).scatter_add_(1,v,-sol["Q"])
        flow.append(injection.masked_fill(~g.fixed_mask,0.))
    return dict(batch=asdict(g),inflow=torch.stack(flow),occ=occ,count=count)


def micro(data,ids,controlled,slot):
    g = mv.MicrovascularBatch(**data["batch"]).slice(ids)
    fixed = g.fixed_mask.clone()
    fixed[controlled,1:] = False
    g = replace(g,fixed_mask=fixed,bc_pressure=g.bc_pressure.masked_fill(~fixed,0.),
                node_inflow=data["inflow"][slot,ids].masked_fill(fixed,0.))
    co = g.coordinates()
    x = co.to_shares(g.d_init)
    return Microvascular(g,x/x.sum(1,True),occlusion=data["occ"][slot,ids]),Task()


def batches(data,kind,epoch,seed):
    m = len(data["batch"]["edge_mask"])
    order = torch.randperm(m,generator=torch.Generator().manual_seed(166000+seed*1000+epoch))
    for block in order.split(8 if kind=="micro" else 4):
        ids = block.repeat(2)
        flag = torch.arange(len(ids))>=len(block)
        if kind=="micro":
            count = data["count"][ids]
            slot = torch.where(((epoch+ids)%2==1)&(count>0),1+(epoch//2)%count.clamp_min(1),0)
            yield micro(data,ids,flag,slot)
        else:
            factor = 1.+.5*((epoch+ids)%2).double()
            yield water(data,ids,flag,factor)


def individual(data,kind,tag):
    for j in range(len(data["batch"]["edge_mask"])):
        ids = torch.tensor([j])
        for high in (False,True):
            for stress in (False,True):
                if kind=="water":
                    label = "unequal" if high else "equal"
                    ds,task = water(data,ids,torch.tensor([high]),torch.tensor([1.5 if stress else 1.]))
                else:
                    if stress and not data["count"][j]:
                        continue
                    label = "N" if high else "D"
                    ds,task = micro(data,ids,torch.tensor([high]),torch.tensor([int(stress)]))
                yield f"{tag}/{j}/{label}/{int(stress)}",ds,task


def unpack(key):
    seal = json.loads((BASE/"manifest.json").read_bytes())
    path = BASE/(key+".pt")
    assert sha(path)==seal["groups"][key]["hash"]
    return torch.load(path,weights_only=True,map_location="cpu")


@torch.no_grad()
def prepare(training):
    torch.set_num_threads(1)
    select()
    assert sha(training)=="158c2021e279e62db621d333ffc01c40ce2eadc89038515b684c0bc2fae42de7"
    old = torch.load(training,weights_only=True,map_location="cpu")["D"]
    jobs = torch.load(TASKS/"public/tasks.pt",weights_only=True,map_location="cpu")
    BASE.mkdir(exist_ok=False)
    records = {}
    for kind in ("micro","water"):
        check = Separation()
        cls = hw.WaterNetworkBatch if kind=="water" else mv.MicrovascularBatch
        for packet in jobs.values():
            if packet["kind"]==kind:
                for sample in packet["blocks"].values():
                    g = cls(**sample["inputs"]["batch"])
                    for i in range(len(g.node_mask)):
                        check.add("public",topology(g,i))
        print(kind,"public",len(check.keys),flush=True)
        sets = {"train":micro_group(cls(**old)),
                "val":micro_group(mv.generate_synthetic_microvascular_dataset(
                    num_graphs=16,n_min=18,n_max=26,seed=16165001))} if kind=="micro" else {
                    "train":water_group(64,22,16166001),"val":water_group(16,22,16166002),
                    "fresh22":water_group(16,22,16166003),"fresh42":water_group(16,42,16166004)}
        for tag,data in sets.items():
            g = cls(**data["batch"])
            group = kind+"_"+tag
            ids = [check.add(tag,topology(g,i)) for i in range(len(g.node_mask))]
            path = BASE/(group+".pt")
            torch.save(data,path)
            info = dict(graphs=len(ids),ids=ids,hash=sha(path))
            if kind=="micro":
                info["events"] = int(data["count"].sum())
                assert tag!="train" or info["events"]==188
                batch,_ = next(batches(data,kind,0,0))
                sol = batch.observe(batch.initial,reference=False).equilibrium.state
                for state in (sol.q,sol.p):
                    torch.testing.assert_close(*state.chunk(2),atol=1.e-8,rtol=1.e-8)
            else:
                bad = {}
                for key,ds,task in individual(data,kind,tag):
                    obs = ds.observe(ds.initial,reference=False)
                    short = not bool(task.score(obs,obs)[1]>=0)
                    bad[key] = short
                info["deficient"] = bad
                info["n_bad"] = sum(bad.values())
            records[group] = info
            print(group,len(ids),info.get("n_bad",info.get("events")),flush=True)
    seal = dict(spec=sha(SPEC),builder=sha(Path(__file__)),public=sha(TASKS/"public/tasks.pt"),
                parent=sha(training),groups=records)
    (BASE/"manifest.json").write_text(json.dumps(seal,indent=2))
    print(sha(BASE/"manifest.json"))


if __name__=="__main__":
    prepare(Path(sys.argv[1]))

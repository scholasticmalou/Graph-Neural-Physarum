"""Synthetic-only panel builder. Do not open the bundled split with held-out data."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import os
import networkx as nx
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
X9 = Path(os.environ["GENFP_X9"])
X10 = Path(os.environ["GENFP_X10"])
sys.path.insert(0,str(X9))
from p2_coordination import ops, sha, read, save, X3, OUT, state, rollout, new_state
from p2_factors import old

SPEC = ROOT/"GENFP_MICRO_PATH_SCALE_2026-12-15.md"
SIZES = (42,150,300)
PH = ops.physics
assert sha(SPEC) == "70452eea18fb2de987494540322b36d7538b1f9ff96fc5616bbae66954ce80c1"
assert sha(X3/"finished.json")=="32d05957a55d65ef6afdec3ecdc13cb4a459730ed75fe47b0994653dfe7adb3f"
assert sha(OUT/"sealed.json")=="d6619b781d7fa0f17618bacec618c6f65ef31a777a3ac220cdf16d054d2db0b2"
assert sha(X10/"sealed.json")=="ccd79ce3c145b9db629277b8b06632e9c53079a81a53dd0533ad1b0d1d6ad7ed"
assert sha(Path(PH.__file__))=="41ac664cc78a811f150842427f50216f153eb4e1ba4b544170737293f2828574"
HIST=read(X3/"finished.json")["setup"]
PANELS=ROOT/"inputs"


def restore_small(g,tag):
    # Restore the original separate-square rounding, then bind the original service identities.
    pts=g.coords[:,:,:2]
    a,b=g.edge_index.unbind(1)
    def ends(idx):
        return pts.gather(1,idx[:,:,None].expand(-1,-1,2))
    dx,dy=(ends(a)-ends(b)).unbind(2)
    lengths=torch.from_numpy((dx*dx+dy*dy).numpy()**.5).clamp_min(30.)*g.edge_mask
    assert (g.lengths-lengths).abs().max()<1.e-11
    g.lengths.copy_(lengths)
    assert ops.sample_keys(g)==HIST[tag]["keys"]
    folder=X10/"sq0"
    assert sha(folder/"manifest.json")==read(X10/"sealed.json")["jobs"]["sq0"]
    key="e_"+tag+"_D"
    file=folder/(key+".npz")
    assert sha(file)==read(folder/"manifest.json")["raw"][key]["hash"]
    with np.load(file) as z:
        g.budget.copy_(torch.from_numpy((np.pi/4*lengths.numpy()*100).sum(1)))
        floor=torch.from_numpy(z["qmin"])
        cap=torch.from_numpy(z["tgt"])
        changes=int((g.capillary_mask!=cap).sum())
        g.capillary_mask.copy_(cap)
        g.q_min_capillary.copy_(floor)
        np.testing.assert_allclose(old.start(g).numpy(),z["x"][0],rtol=0.,atol=1.e-14)
        return changes, z["Q"][0]


def stamp():
    return dict(spec=sha(SPEC),source=sha(Path(__file__)),generator=sha(Path(PH.__file__)),
                seal=sha(OUT/"sealed.json"),x10=sha(X10/"sealed.json"),torch=str(torch.__version__))


def write(path, fields):
    temp=path.with_suffix(".partial.npz")
    np.savez_compressed(temp, **{k:(v.detach().numpy() if torch.is_tensor(v) else v) for k,v in fields.items()})
    temp.replace(path)
    return sha(path)


def graph(g,j):
    net=nx.Graph()
    net.add_nodes_from(range(int(g.node_mask[j].sum())))
    net.add_edges_from(g.edge_index[j,:,g.edge_mask[j]].T.tolist())
    assert nx.is_connected(net)
    return net


def descriptors(g,j):
    net=graph(g,j)
    dist=nx.multi_source_dijkstra_path_length(net,[0,1,2,3],weight=None)
    pairs=g.edge_index[j,:,g.capillary_mask[j]].T.tolist()
    hops=[min(dist[a],dist[b]) for a,b in pairs]
    return dict(n=len(net),m=net.number_of_edges(),diam=nx.diameter(net),caps=len(pairs),
                far=sum(v>2 for v in hops),hops=max(hops),median=float(np.median(hops)),
                bridges=sum(1 for _ in nx.bridges(net)))


def build(tag):
    torch.set_num_threads(1)
    if isinstance(tag,int):
        args=(24,tag,tag,12151000+tag)
    else:
        args={"id_24":(24,18,26,9303),"ood_42":(16,38,46,9404)}[tag]
    meta=PANELS/f"panel_{tag}.json"
    if meta.exists():
        assert read(meta)["stamp"]==stamp()
        return str(tag),sha(meta)
    with ops.count() as cnt:
        g=PH.generate_synthetic_microvascular_dataset(num_graphs=args[0],n_min=args[1],n_max=args[2],seed=args[3])
        changes=0
        if isinstance(tag,str):
            changes,history=restore_small(g,tag)
        keys=ops.sample_keys(g)
        info=[descriptors(g,i) for i in range(len(keys))]
        assert min(r["caps"] for r in info)>0 and len(set(keys))==len(keys)
        if isinstance(tag,int):
            events=PH.select_thrombosis_events(g,top_k_per_graph=2)
            for e in events:
                j,i=e["graph_idx"],e["occluded_edge"]
                a,b=g.edge_index[j,:,i].tolist()
                net=graph(g,j)
                net.remove_edge(a,b)
                assert nx.is_connected(net) and not g.capillary_mask[j,i]
        else:
            assert keys==HIST[tag]["keys"]
            events=HIST["event_"+tag]["events"]
        init=ops.solve(g,g.coordinates(),old.start(g))
        if isinstance(tag,str):
            np.testing.assert_allclose(init["Q"].numpy(),history,rtol=1.e-9,atol=1.e-9)
        n=ops.flow_boundary(g,init)
        alt=ops.solve(n,n.coordinates(),old.start(n))
        assert init["cap_feasible"].all() and alt["cap_feasible"].all()
        assert (n.fixed_mask.sum(1)==1).all() and (g.fixed_mask.sum(1)==4).all()
        discrepancy={k:float((alt[k]-init[k]).abs().max()) for k in ("Q","P","dissipation")}
        for k in discrepancy:
            torch.testing.assert_close(alt[k],init[k],atol=1.e-8,rtol=1.e-9)
    path=meta.with_suffix(".pt")
    torch.save(dict(D=vars(g),N=vars(n)),path)
    save(meta,dict(stamp=stamp(),tag=tag,args=args,events=events,keys=keys,descriptors=info,
                   counts=dict(cnt),delta=discrepancy,data=sha(path),restored_targets=changes))
    print("Panel",tag,len(keys),len(events),"targets",np.mean([r["caps"] for r in info]),flush=True)
    return str(tag),sha(meta)


def panel(tag):
    rec=read(ROOT/"panels.json")
    meta=PANELS/f"panel_{tag}.json"
    assert rec["panels"][str(tag)]==sha(meta) and rec["stamp"]==stamp()
    info=read(meta)
    path=meta.with_suffix(".pt")
    assert info["data"]==sha(path)
    g={k:PH.MicrovascularBatch(**r) for k,r in torch.load(path,weights_only=True).items()}
    assert ops.sample_keys(g["D"])==info["keys"]
    return g,info


def event_data(g,info):
    ids=torch.tensor([e["graph_idx"] for e in info["events"]])
    pipes=torch.tensor([e["occluded_edge"] for e in info["events"]])
    h=g.slice(ids)
    mask=torch.zeros_like(h.edge_mask).scatter(1,pipes[:,None],True)
    assert (mask & h.edge_mask).sum()==len(ids) and not (mask & h.capillary_mask).any()
    return h,mask,ids


if __name__=="__main__":
    assert not (ROOT/"panels.json").exists()
    PANELS.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        items=dict(pool.map(build,("id_24","ood_42",*SIZES)))
    taken=set(k for tag,d in HIST.items() if not tag.startswith("event") for k in d["keys"])
    for tag in SIZES:
        keys=read(PANELS/f"panel_{tag}.json")["keys"]
        prior=ROOT/f"panel_{tag}.json"
        if prior.exists():
            assert keys==read(prior)["keys"] and read(prior)["events"]==read(PANELS/prior.name)["events"]
        assert not taken.intersection(keys)
        taken.update(keys)
    save(ROOT/"panels.json",dict(stamp=stamp(),panels=items))
    print("SEALED",sha(ROOT/"panels.json"))

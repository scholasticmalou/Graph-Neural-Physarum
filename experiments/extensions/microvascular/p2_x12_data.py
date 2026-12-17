"""Synthetic-only X12 training and evaluation inputs."""
from pathlib import Path
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
X11=Path(os.environ["GENFP_X11"])
sys.path.append(str(X11))
from p2_x11_panel import (PH,ops,HIST,old,write,read,save,sha,panel,event_data,
                          descriptors,OUT,X9,new_state,state)
from p2_factors import CACHE

SPEC=ROOT/"GENFP_MICRO_DUAL_PATH_2026-12-15.md"
FOLDER=ROOT/"inputs"
SIZES=(42,150,300)
ARMS=("f_near","f_path","live","l_near","l_path")
assert sha(SPEC)=="d2849baf9631a973a9ff99873704509388b61c98331aa0a8b82073bc244d9a04"
assert sha(CACHE)=="85bab624cfc36203db4cce5f02aeb227a01681c74c02f88c2cee2092d824c029"
assert sha(X11/"panels.json")=="0732b141ca6ad3fb941ca83fbd990a6d10871d42d69168f55a9f632b9b0bf1e6"


def meta(tag):
    ref=read(ROOT/"panels.json")
    filename=FOLDER/f"{tag}.json"
    assert sha(filename)==ref[str(tag)] and read(filename)["code"]==sha(Path(__file__))
    return read(filename)


def bundle(tag):
    info=meta(tag)
    path=FOLDER/f"{tag}.pt"
    assert sha(path)==info["digest"]
    return {k:PH.MicrovascularBatch(**v) for k,v in torch.load(path,weights_only=True).items()}, info


def batches(seed):
    graphs,info=bundle("train")
    g=graphs["D"]
    assert info["keys"]==HIST["train_64"]["keys"]
    cache=torch.load(CACHE,weights_only=True)
    source=OUT/f"err_sq{seed}"/"history.json"
    assert sha(source)==read(OUT/"sealed.json")["experiments"][f"err_sq{seed}"]["history"]
    for j,r in enumerate(read(source)):
        ids=torch.tensor(r["ids"])
        slot=torch.zeros_like(ids)
        cnt=cache["count"][ids]
        active=((j//16+ids)%2==1)&(cnt>0)
        slot[active]=1+(j//32)%cnt[active]
        occ=cache["occ"][slot,ids]
        assert r["step"]==j and occ.nonzero().tolist()==r["event"] and int(occ.sum())*2==r["damaged"]
        init={"Q":cache["flow"][slot,ids]}
        pair=ops.paired(g.slice(ids),init)
        yield {k:r[k] for k in ("step","ids","lr","event","damaged")},pair,torch.cat((occ,occ)) if occ.any() else None


def restore(g):
    pts=g.coords[:,:,:2]
    a,b=g.edge_index.unbind(1)
    def ends(idx):
        return pts.gather(1,idx[:,:,None].expand(-1,-1,2))
    dx,dy=(ends(a)-ends(b)).unbind(2)
    lengths=torch.from_numpy((dx*dx+dy*dy).numpy()**.5).clamp_min(30.)*g.edge_mask
    assert (g.lengths-lengths).abs().max()<1.e-11
    g.lengths.copy_(lengths)
    assert ops.sample_keys(g)==HIST["train_64"]["keys"]
    budgets=[(np.pi/4*row[mask].numpy()*100).sum() for row,mask in zip(lengths,g.edge_mask)]
    g.budget.copy_(torch.tensor(budgets,dtype=torch.double))
    cache=torch.load(CACHE,weights_only=True)
    changes=0
    for j in range(g.batch_size):
        a,b=g.edge_index[j]
        mid=.5*(g.coords[j,a,0]+g.coords[j,b,0])
        eligible=g.edge_mask[j]&(a>=4)&(b>=4)&(mid>=250)&(mid<=950)
        if not eligible.any():
            eligible=g.edge_mask[j]&(a>=4)&(b>=4)
        assert eligible.any()
        # The reference percentile is computed on the single unpadded graph.
        n,m=int(g.node_mask[j].sum()),int(g.edge_mask[j].sum())
        one=g.slice(slice(j,j+1))
        cuts={}
        for name in ("coords","node_mask","fixed_mask","bc_pressure","node_inflow"):
            cuts[name]=getattr(one,name)[:,:n]
        for name in ("lengths","edge_mask","hematocrit","capillary_mask","q_min_capillary","d_init"):
            cuts[name]=getattr(one,name)[:,:m]
        one=replace(one,**cuts,edge_index=one.edge_index[:,:,:m])
        q=PH.solve_microvascular_flow(one.d_init,one)["Q"][0].abs()
        active=eligible[:m]&(q>=float(np.percentile(q[eligible[:m]].numpy(),25)))&(q>.05)
        changes+=int((active!=g.capillary_mask[j,:m]).sum())
        g.capillary_mask[j,:m]=active
        g.q_min_capillary[j,:m]=torch.where(active,.65*q,0.)
    sol=ops.solve(g,g.coordinates(),old.start(g))
    diff=float((sol["Q"]-cache["flow"][0]).abs().max())
    assert diff<1.e-8 and not (cache["occ"]&g.capillary_mask[None]).any()
    assert (cache["count"].sum()==188) and sol["cap_feasible"].all()
    return dict(max_flow_difference=diff,changed_percentile_slots=changes,events=188)


def create(tag):
    torch.set_num_threads(1)
    path=FOLDER/f"{tag}.pt"
    args=(64,18,26,9101) if tag=="train" else (24,tag,tag,12152000+tag)
    with ops.count() as counts:
        g=PH.generate_synthetic_microvascular_dataset(num_graphs=args[0],n_min=args[1],n_max=args[2],seed=args[3])
        if tag=="train":
            audit=restore(g)
            events=[]
            raw=dict(D=vars(g))
        else:
            events=PH.select_thrombosis_events(g,top_k_per_graph=2)
            z=ops.solve(g,g.coordinates(),old.start(g))
            ng=ops.flow_boundary(g,z)
            q=ops.solve(ng,ng.coordinates(),old.start(ng))
            for key in ("Q","P"):
                torch.testing.assert_close(z[key],q[key],atol=1.e-8,rtol=1.e-8)
            assert z["cap_feasible"].all() and q["cap_feasible"].all()
            audit=dict(delta=float((q["Q"]-z["Q"]).abs().max()))
            raw=dict(D=vars(g),N=vars(ng))
    keys=ops.sample_keys(g)
    torch.save(raw,path)
    report=dict(tag=tag,keys=keys,code=sha(Path(__file__)),events=events,counts=dict(counts),
                audit=audit,digest=sha(path),args=args,spec=sha(SPEC),
                descriptors=[descriptors(g,i) for i in range(len(keys))])
    save(path.with_suffix(".json"),report)
    print(tag,len(keys),len(events),audit,flush=True)
    return str(tag),sha(path.with_suffix(".json"))


if __name__=="__main__":
    assert not (ROOT/"panels.json").exists()
    FOLDER.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        done=dict(pool.map(create,["train",*SIZES]))
    seen={k for v in HIST.values() for k in v["keys"]}
    for n in SIZES:
        seen.update(read(X11/"inputs"/f"panel_{n}.json")["keys"])
    for n in SIZES:
        new=read(FOLDER/f"{n}.json")["keys"]
        assert len(set(new))==len(new) and not seen.intersection(new)
        seen.update(new)
    save(ROOT/"panels.json",done)
    print("SEALED",sha(ROOT/"panels.json"))

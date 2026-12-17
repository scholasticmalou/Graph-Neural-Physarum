"""Independent paired water panels. Witness generation never calls a policy."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import torch
from run_genfp_water_d2 import propose
from run_genfp_water_w1_independent import topology_keys
from train_genfp_boundary_heads import load_panels
from genfp_water_d2 import load_graphs
from water_boundary_head_pair import ADAPTER,paired_panel,solve_hazen_williams,uniform_native_shares
from src.determinism import enable_strict_determinism,sha256_file
from src.hanoi_hydraulics import WaterNetworkBatch


SPLITS={"train":(64,18,26,430126),"val":(16,18,26,430226),
        "id":(24,18,26,430326),"ood":(16,38,46,430426)}


def heads(g,c,x):
    return solve_hazen_williams(c.to_native(x),g)["H"].amin(1)


@torch.no_grad()
def construct(g):
    c=ADAPTER.coordinates(g)
    start=uniform_native_shares(c)
    users=g.node_mask & ~g.effective_res_mask()
    w=start
    # A feasible witness from energy descent, independent of the new pressure targets.
    for _ in range(8):
        with torch.enable_grad():
            z=w.detach().requires_grad_()
            loss=solve_hazen_williams(c.to_native(z),g)["mean_diss_kw"].sum()
            grad,=torch.autograd.grad(loss,z)
        direction=-grad.masked_fill(~g.edge_mask,0.)
        w=propose(w,.6*direction/direction.abs().amax(1,keepdim=True).clamp_min(1e-12),c)
    W=heads(g,c,w)
    x=start+.6*(w-start)
    H=heads(g,c,x)
    c.require_feasible(x)
    c.require_feasible(w)
    gap=W-H
    can=(gap>0.002)&users
    viable=can.sum(1)>=.8*users.sum(1)
    viable &= (gap.masked_fill(~users,-torch.inf).amax(1)>5.01)
    viable &= torch.minimum(H,W).masked_fill(~users,torch.inf).amin(1)>3.
    return dict(start=start,x=x,w=w,H=H,W=W,valid=viable)


def build(name,*,spec=None,max_pools=17):
    size,low,high,seed=SPLITS[name] if spec is None else spec
    ids=[]
    samples=[]
    offset=0
    while len(ids)<size:
        if offset>=max_pools:
            raise ValueError("Too few paired witnesses")
        g=paired_panel((96,low,high,seed+offset))
        panel=[construct(h) for h in g]
        viable=panel[0]["valid"] & panel[1]["valid"]
        for j in viable.nonzero().flatten().tolist()[:size-len(ids)]:
            ids.append((offset,j))
            samples.append([(h.slice(slice(j,j+1)),{k:t[j:j+1] for k,t in p.items()})
                            for h,p in zip(g,panel)])
        offset+=1
        print(name,"pool",offset,int(viable.sum()),"total",len(ids),flush=True)
    # All selected candidates in a pool must share the same padding layout.
    out=[]
    for head in range(2):
        sub=[s[head] for s in samples]
        data={}
        for k,v in vars(sub[0][0]).items():
            if not isinstance(v,torch.Tensor):
                data[k]=v
                continue
            items=[getattr(h,k) for h,p in sub]
            shape=[max(t.size(i) for t in items) for i in range(v.ndim)]
            shape[0]=len(items)
            merged=v.new_zeros(shape)
            for j,t in enumerate(items):
                merged[(slice(j,j+1),)+tuple(slice(n) for n in t.shape[1:])]=t
            data[k]=merged
        graph=WaterNetworkBatch(**data)
        c=ADAPTER.coordinates(graph)
        pack={"graph":data}
        for k in ("x","w","start"):
            pack[k]=torch.cat([torch.nn.functional.pad(p[k],(0,graph.num_edges-p[k].size(1))) for h,p in sub])
            c.require_feasible(pack[k])
        H,W=[heads(graph,c,pack[k]) for k in ("x","w")]
        users=graph.node_mask & ~graph.effective_res_mask()
        gap=W-H
        safe=torch.where(users,torch.minimum(H,W)-3.,graph.effective_h_min())
        target=H.masked_fill(~users | (gap<=5.01),torch.inf).argmin(1)
        critical=torch.zeros_like(users)
        mixed=safe.clone()
        wide=torch.where(users & (gap>.002),H+torch.minimum(.8*gap,torch.full_like(gap,2.)),safe)
        for j,i in enumerate(target.tolist()):
            candidates=((gap[j]>=0)&users[j]).nonzero().flatten()
            eligible=candidates[candidates!=i]
            near=eligible[H[j,eligible].argsort()[:max(1,int(users[j].sum())//4)]]
            critical[j,near]=True
            mixed[j,near]=H[j,near]-(.05+.05*(j%5))
            mixed[j,i]=wide[j,i]=H[j,i]+1+j%5
        for tag,bound in (("tight",mixed),("wide",wide)):
            assert (W[users]>=bound[users]-1e-8).all()
            frac=((bound>H)&users).sum(1)/users.sum(1).double()
            if tag=="tight":
                assert (((bound>H)&users).sum(1)==1).all()
                assert critical.any(1).all() and (users & ~critical & (H-bound>=2.99)).any(1).all()
            else:
                assert (frac>=.8).all()
            pack[tag]=bound
        pack.update(target=target,critical=critical)
        out.append(pack)
    torch.save(dict(ids=ids,blocks=out,pools=offset),f"{name}.pt")


def seal():
    used=set()
    for p in ("panels.pt","fresh.pt"):
        for pair in load_panels(Path(p),"cpu")[0].values():
            used.update(topology_keys(pair[0]))
    for g in load_graphs().values():
        used.update(topology_keys(g))
    info={}
    for name in SPLITS:
        path=Path(f"{name}.pt")
        blob=torch.load(path,weights_only=True)
        keys=[list(topology_keys(WaterNetworkBatch(**p["graph"]))) for p in blob["blocks"]]
        assert keys[0]==keys[1] and len(set(keys[0]))==SPLITS[name][0] and not used.intersection(keys[0])
        used.update(keys[0])
        info[name]=dict(sha256=sha256_file(path),keys=keys[0],pools=blob["pools"],ids=blob["ids"])
    Path("frozen.json").write_text(json.dumps(info,indent=2))
    print("sealed",sha256_file(Path("frozen.json")))


if __name__=="__main__":
    torch.set_num_threads(1)
    enable_strict_determinism(0)
    seal() if sys.argv[1]=="seal" else build(sys.argv[1])

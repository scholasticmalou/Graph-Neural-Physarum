"""U1: freeze-only evaluations on synthetic tasks; readings never select an epoch."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from time import perf_counter
from pathlib import Path
import csv
import sys

from micro_drive import (HERE, X27, TRAIN, torch, PH, core, ops, get, read, save, sha, drive_features,
                         initialize, state, mixed, run, train_data, retreat, checked, TransportPair)
from drive_fit import contract
from src.datasets import generate_delaunay_dataset
from src.material_coordinates import MaterialCoordinates
from src.box_softmax import box_softmax
import numpy as np

OUT = HERE/"eval"
SPLITS = ("id_24","ood_42",42,150)
ARMS = ("B04","total","split")


def trained(arm, seed):
    if arm=="B04":
        return get("B04",seed)[0], None
    proof=read(TRAIN/"sealed.json")
    folder=TRAIN/f"{arm}{seed}"
    assert proof["files"][folder.name]==sha(folder/"done.json")
    meta=read(folder/"done.json")
    assert meta["model"]==sha(folder/"e24.pt") and meta["lock"]==proof["lock"]
    net,layer=initialize(arm,seed)
    assert state(net.state_dict())==meta["weights"]
    layer.load_state_dict(torch.load(folder/"e24.pt",weights_only=True))
    return net,layer.requires_grad_(False).eval()


def inputs(tag):
    if isinstance(tag,int):
        return PH.generate_synthetic_microvascular_dataset(num_graphs=24,n_min=tag,n_max=tag,seed=16128000+tag)
    return core.original.prev.get_graphs(tag)[0]["D"][0]


def path_rows(group, arm, seed, keys, p, ok, moves, delta):
    out=[]
    for i,key in enumerate(keys):
        s="".join(str(int(k)) for k in ok[:,i])
        win=ok[:,i] & (p[:,i]<p[0,i]*(1-1e-8))
        out.append(dict(group=group,arm=arm,seed=seed,graph=key,i=i,states=s,
                        first=int(win[1]),last=int(win[-1]),served=int(ok[-1,i]),
                        held=int(s=="1"*16),losses=s.count("10"),ever=int("1" in s),
                        start=float(p[0,i]),power=float(p[-1,i]),relative=float(p[-1,i]/p[0,i]),
                        cum=float(moves[:,i].sum()),max_change=float(delta[:,i].max())))
    return out


def export(key, rows, tensors, cost):
    csv_file = OUT/(key+".csv")
    with csv_file.open("w", newline="") as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    field=OUT/(key+".npz")
    np.savez_compressed(field, **tensors)
    record=dict(csv=sha(csv_file),arrays=sha(field),n=len(rows),cost=cost)
    save(OUT/(key+".json"),record)
    print(key,len(rows),"wins",sum(a["last"] for a in rows), "held",sum(a["held"] for a in rows),flush=True)
    return key,sha(OUT/(key+".json"))


def inspect(r,g,base):
    flow=ops.Flow(g)
    data={**ops.compress(r["frames"]), **ops.compress(r["actions"])}
    for x in data["x"]:
        g.coordinates().require_feasible(x)
    for name in ("P","Q"):
        torch.testing.assert_close(data[name][0],base[name],atol=1e-8,rtol=1e-8)
    assert r["ok"][0].all() and torch.equal(data["cap_deficit"].amax(-1)<=1e-6,r["ok"])
    net=torch.stack([flow.net(q) for q in data["Q"]])
    balance=(net-g.node_inflow.masked_fill(~flow.free,0.)).abs().max()
    assert balance<1e-8
    high=(data["P"]-g.bc_pressure).masked_fill(~g.fixed_mask,0.).abs().max()
    assert high<1e-10
    x,p,q=data["x"],data["P"],data["Q"]
    change=data["proposal"]-x[:-1]
    torch.testing.assert_close(x[1:],x[:-1]+data["alpha"][...,None]*change,atol=1e-11,rtol=0)
    dp=torch.stack([flow.drop(a) for a in p])
    act=(dp*q).sum(2)*ops.POWER
    torch.testing.assert_close(act,data["power"],atol=1e-9,rtol=1e-9)
    assert torch.equal(data["alpha"],data["original_alpha"])
    return data


@torch.no_grad()
def micro(job):
    seed,tag,arm=job
    d=inputs(tag)
    keys=ops.sample_keys(d)
    net,model=trained(arm,seed)
    rows,tensors,cost=[],{},{}
    for loc in ([(0,3)] if isinstance(tag,str) else [(0,3),(1,2)]):
        g,base,setup=mixed(d,loc)
        before=perf_counter()
        if model is None:
            with retreat("B04"),checked() as fixes:
                r=core.rollout(net,g,None,"both",True)
            r["peak_change"]=torch.zeros_like(r["ell"])
        else:
            r=run(net,model,g,record=True)
        key=f"M_{tag}_{loc[0]}{loc[1]}"
        cost[key]=dict(wall=perf_counter()-before,setup=setup,ledger=r["info"])
        data=inspect(r,g,base)
        if arm=="B04" and isinstance(tag,str):
            proof=read(X27/"mixed/complete.json")
            group=f"B04{seed}_{tag}"
            path=X27/f"mixed/fields/{group}.npz"
            assert sha(path)==proof["jobs"][group]["raw"]
            with np.load(path) as z:
                for k in ("Q","x","power","alpha","theta"):
                    np.testing.assert_array_equal(data[k].numpy(),z[k])
        tensors.update({key+"/"+k:v for k,v in data.items() if k in
                        ("x","Q","G","P","power","theta","alpha","low","w","source","full","proposal",
                         "q_s","q_f","move","actual_pred","executed_preview","features","error","inputs")})
        tensors[key+"/ok"]=r["ok"]
        rows.extend(path_rows(key,arm,seed,keys,data["power"],r["ok"],data["move"],r["peak_change"]))
    return export(f"micro_{tag}_{arm}{seed}",rows,tensors,cost)


def electrical(n, gamma):
    g=generate_delaunay_dataset(32,n,n,num_scenarios=2,seed=16129000+n,dtype=torch.float64)
    a,b=g.edge_index.unbind(1)
    A=torch.nn.functional.one_hot(a,n).double()-torch.nn.functional.one_hot(b,n).double()
    L=g.lengths.masked_fill(~g.edge_mask,1.)
    B=(L*g.edge_mask).sum(1)
    co=MaterialCoordinates(L,B,g.edge_mask,gamma,.25,2.)
    x0=co.to_shares(torch.ones_like(L))
    bc=torch.zeros((32,n),dtype=torch.float64)
    bc[:,0:2]=1.
    net=lambda q:(A.transpose(1,2)@q[...,None]).squeeze(2)
    def solve(x,ids,j):
        co.require_feasible(x)
        G=co.to_native(x).masked_fill(~g.edge_mask,0.)/L
        live=torch.ones(n,dtype=torch.bool)
        live[list(ids)]=False
        C=A[:,:,live]
        d0=(A[:,:,~live]@bc[:,~live,None]).squeeze(2)
        mat=C.transpose(1,2)@(G[...,None]*C)
        rhs=-net(G*d0)[:,live]
        p=torch.linalg.solve(mat,torch.stack((rhs+j[:,live],rhs),2))
        dp=C@p+d0[...,None]
        q=dp*G[...,None]
        assert (net(q[...,0])[:,live]-j[:,live]).abs().max()<1e-9 and net(q[...,1])[:,live].abs().max()<1e-9
        return TransportPair(q[...,0],dp[...,0],q[...,1],dp[...,1])
    ref=solve(x0,(0,1,2,3),torch.zeros_like(bc))
    j=net(ref.flux)
    j[:,4:]=0.
    assert torch.equal(ref.flux,ref.reference_flux)
    test=solve(x0,(0,3),j)
    torch.testing.assert_close(test.flux,ref.flux,rtol=1e-9,atol=1e-9)
    return co,x0,solve,j,ops.sample_keys(g)


@torch.no_grad()
def linear(job):
    seed,n,arm=job
    _, net=trained(arm,seed)
    rows, fields, costs = [],{},{}
    for gamma in (.5,1.5):
        co,x,solve,j,keys=electrical(n,gamma)
        group=f"L_{n}_{gamma}"
        ps,states,peak=[],[x],[]
        before=perf_counter()
        for t in range(16):
            r=solve(x,(0,3),j)
            ps.append((r.flux*r.drop).sum(1))
            if t==15:
                break
            d=net(r,x,co.edge_mask) if net is not None else torch.zeros_like(x)
            peak.append(d.abs().amax(1))
            x=box_softmax(x.masked_fill(~co.edge_mask,1.).log()+d,co)
            states.append(x)
        p,xs=torch.stack(ps),torch.stack(states)
        assert torch.isfinite(p).all() and p.min()>0.
        if net is None:
            torch.testing.assert_close(p[-1],p[0],atol=1e-10,rtol=1e-10)
        fields[group+"/power"]=p
        fields[group+"/x"]=xs
        costs[group]=dict(wall=perf_counter()-before, factors=16*32, rhs=32*32,
                          setup_factors=2*32,setup_rhs=4*32)
        rows.extend(path_rows(group,arm,seed,keys,p,torch.ones_like(p,dtype=torch.bool),
                              ops.tv(xs[1:],xs[:-1]),torch.stack(peak)))
    return export(f"linear_{n}_{arm}{seed}",rows,fields,costs)


def isolation():
    _,_,train,_=train_data()
    seen=set(train)
    assert len(seen)==64
    tests={}
    for tag in SPLITS:
        keys=ops.sample_keys(inputs(tag))
        assert len(set(keys))==len(keys) and seen.isdisjoint(keys)
        tests[str(tag)]=keys
        seen.update(keys)
    for n in (24,64):
        keys=electrical(n,.5)[-1]
        assert len(set(keys))==32 and seen.isdisjoint(keys)
        tests[f"L{n}"]=keys
        seen.update(keys)
    return tests


@torch.no_grad()
def regression():
    # Prove zero residual from public driving support, then read every mother trajectory.
    report=read(X27/"release/complete.json")
    count=0
    for tag in core.original.prev.TAGS:
        graphs,meta=core.original.prev.get_graphs(tag)
        for side,(g,_,mask) in graphs.items():
            flow=ops.Flow(g)
            if side=="N":
                assert (g.fixed_mask.sum(1)==1).all()
            else:
                assert not g.node_inflow.masked_fill(~flow.free,0.).any()
            for seed in (0,1):
                job=f"B04{seed}_"+(side if tag==300 else "small")
                block=f"{tag}_{side}"
                p=X27/"release"/(job+".json")
                assert sha(p)==report["jobs"][job]
                z=read(p)
                assert z["fields"][block]["history"]==meta["keys"]
                source=X27/"fields"/(job+"_"+block+".npz")
                assert sha(source)==z["fields"][block]["raw"]
                with np.load(source) as raw:
                    q,prs,x=[torch.from_numpy(raw[k][:-1]) for k in ("Q","P","x")]
                dp=torch.stack([flow.drop(t) for t in prs])
                q0,d0=(q,dp) if side!="N" else (q*0,dp*0)
                obs=TransportPair(*[t.flatten(0,1) for t in (q,dp,q0,d0)])
                for name in ("total","split"):
                    layer=trained(name,seed)[1]
                    z=layer(obs,x.flatten(0,1),g.edge_mask.repeat(15,1))
                    assert not z.any()
                count+=g.batch_size
    assert count==894
    return count


if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1:]==["--preflight"]:
        tests=isolation()
        print("isolated",[(k,len(v)) for k,v in tests.items()])
        for s in [(0,24,"B04"),(0,64,"B04")]:
            co,x,solve,j,keys=electrical(s[1],.5)
            assert co.edge_mask.any()
        sys.exit(0)
    mark=read(TRAIN/"sealed.json")
    assert mark["lock"]==contract()
    OUT.mkdir(exist_ok=True)
    assert not (OUT/"complete.json").exists()
    tests=isolation()
    jobs=[(i,t,a) for i in (0,1) for a in ARMS for t in SPLITS]
    spec=HERE/"GENFP_U1_SYNTHETIC_2026-12-16.md"
    with ProcessPoolExecutor(8) as pool:
        f=pool.submit(regression)
        part=dict(pool.map(linear,[(i,n,a) for i in (0,1) for a in ARMS for n in (24,64)]))
        part.update(pool.map(micro,jobs))
        same=f.result()
    save(OUT/"complete.json",dict(code=sha(Path(__file__)),spec=sha(spec),fit=sha(TRAIN/"sealed.json"),
                                 panels=tests,pure_graph_seeds=same,parts=part))
    print("PASS",len(part),same,sha(OUT/"complete.json"))

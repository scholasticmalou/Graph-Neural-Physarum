"""Frozen P0 replay: path contractions for proposed corrections, plus a separate Sec-y reference."""
from pathlib import Path
from types import SimpleNamespace
from multiprocessing import get_context
from time import perf_counter
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"archive/path_binding_20261214"
P = (ROOT/"archive/absolute_service_20261214").resolve()
B = ROOT/"archive/functional_hold_p1b_20261214"
PLAN = ROOT/"experiments/protocols/GENFP_PATH_BINDING_2026-12-14.md"
sys.path.insert(0,str(P))
from assess import c, a, setup, trial, e, digest, write_result, track_gga_calls
from genfp_sec_ppr import assembly, HW_KAPPA
from genfp_coord_branch import unit_routes
from src.hanoi_hydraulics import solve_hazen_williams
from run_genfp_water_w1_independent import topology_keys


def validate():
    assert digest(P/"evaluated.json")=="ad9dddc6a399a35cae412de81d06759be99dbb75edbf119c6f2058516d1bd94b"
    assert digest(B/"inputs.npz")=="6afa343808917135886a7e71a5c512caf7b7d6dfbba85e8a6dee874b5961a3a5"
    assert digest(B/"results.json")=="10203411e65d7bcbf1ff27dc3b002bc4c9d94c4df7a0d3b553f1a92026f448e6"
    assert trial.check()==e.read(P/"sealed.json")["gate"]
    refs = [PLAN,Path(__file__),P/"assess.py",P/"evaluated.json",B/"inputs.npz",B/"results.json"]
    refs += [Path(sys.modules[k].__file__) for k in
             ("genfp_coord_branch","genfp_sec_ppr","src.hanoi_hydraulics")]
    return {f.name:digest(f) for f in refs}


def aggregate(head,flow,edges,live,users,values,down):
    """Dual of unit-source routing: contract all queried edge values in one sweep."""
    n,v = head.shape
    i = np.arange(n)
    r = i[:,None]
    left,right = edges[:,0],edges[:,1]
    up = np.where(flow>0,left,right)
    dn = np.where(flow>0,right,left)
    good = live & (flow!=0) & (head[r,up]>head[r,dn])
    node,parent = (up,dn) if down else (dn,up)
    flow_abs = np.where(good & users[r,node],abs(flow),0.)
    total = np.zeros((n,v))
    np.add.at(total,(r,node),flow_abs)
    divisor = total[r,node]
    weight = flow_abs/np.where(divisor>0,divisor,1.)
    # For upstream walks, a node reads its higher-head parents first.
    order = np.argsort((1 if down else -1)*head[r,node],axis=1,kind="stable")
    acc = np.zeros((n,v,values.shape[-1]))
    for edge in order.T:
        sender = node[i,edge]
        other = parent[i,edge]
        acc[i,sender] += weight[i,edge,None]*(values[i,edge]+acc[i,other])
    return acc


def contractions(top, head, flow, vals, check=False):
    b,s,m = flow.shape
    n = b*s
    live = top.edge_mask
    edges = top.edge_index.masked_fill(~live[:,None],0)
    def expand(x):
        return np.repeat(x.numpy(),s,axis=0)
    results = []
    for down in (False,True):
        obs = aggregate(head.numpy().reshape(n,-1),flow.numpy().reshape(n,-1),
                        expand(edges),expand(live),expand(top.free),vals.numpy().reshape(n,m,-1),down)
        obs = torch.from_numpy(obs.reshape(b,s,head.shape[2],-1))
        if check:
            ref = unit_routes(top,flow,head,down)@vals
            torch.testing.assert_close(obs,ref,atol=1.e-11,rtol=1.e-10)
        results.append(obs)
    return torch.cat([*results,results[0][...,2:3]-results[0][...,3:4]],-1)


def select_objects(head, forecast, values, valid):
    # For each current/preview slot use its own worst scenario, then its rank.
    selected = []
    for state in (head,forecast):
        low = state.amin(1)
        ties = state==low[:,None,:]
        avg = (values*ties[...,None]).sum(1)/ties.sum(1)[...,None]
        lowest = low.masked_fill(~valid,torch.inf).topk(2,largest=False).values
        for score in lowest.unbind(-1):
            group = valid & (low==score[:,None])
            assert group.any(1).all()
            selected.append((avg*group[...,None]).sum(1)/group.sum(1)[:,None])
    return torch.stack(selected,1)


def paths(top,co,sol,x,base,final,h,pred,check):
    live = top.edge_mask
    def drop(y):
        ratio = (y.masked_fill(~live,1)/x.masked_fill(~live,1)).pow(-HW_KAPPA/co.exponent)
        return sol["dH"].abs()*ratio[:,None]
    c = (final-base)[:,None].expand_as(sol["Q"])
    relief = drop(base)-drop(final)
    vals = torch.stack((c.relu(),(-c).relu(),relief.relu(),(-relief).relu()),-1)
    response = contractions(top,sol["H"],sol["Q"],vals,check)
    return select_objects(h,pred,response,top.free)


def structural():
    # Split and parallel feeds, zero flow, fixed head and padding.
    head = torch.tensor([[[4.,3.,2.,1.,0.,0.]]],dtype=torch.double)
    flow = torch.tensor([[[4.,1.,1.,1.,1.,2.,0.,0.]]],dtype=torch.double)
    live = torch.tensor([[1,1,1,1,1,1,1,0]],dtype=torch.bool)
    edges = torch.tensor([[[0,1,1,2,2,3,1,-1],[1,2,2,3,3,4,3,-1]]])
    users = torch.tensor([[0,1,1,1,1,0]],dtype=torch.bool)
    v = torch.tensor([[[[1.,0.,2.,0.]]]],dtype=torch.double).expand(1,1,8,4).clone()
    v[:,:,6:,:]=100.
    def calc(qq,ee,values,mask):
        top = SimpleNamespace(edge_index=ee,edge_mask=mask,free=users)
        return contractions(top,head,qq,values,True)
    orig = calc(flow,edges,v,live)
    assert orig[0,0,4,0]==4 and orig[0,0,1,4]==3 and not orig[0,0,0].any()
    ix = [6,3,7,5,2,1,4,0]
    torch.testing.assert_close(orig,calc(-flow[:,:,ix],edges.flip(1)[:,:,ix],v[:,:,ix],live[:,ix]))
    assert not calc(flow,edges,torch.zeros_like(v),live).any()
    fv = orig.repeat(1,2,1,1)
    r = head.repeat(1,2,1)
    fv[:,1] *= 3
    q = select_objects(r,r,fv,users)
    torch.testing.assert_close(q[:,0],orig[:,0,4]*2)
    torch.testing.assert_close(q[:,0],q[:,2])


def preview(g,top,co,x,y,flow):
    L,rhs,*_ = assembly(g,top,co,x,y,flow)
    return torch.linalg.solve(L,rhs).squeeze(-1)

@torch.no_grad()
def replay(job):
    i,task,sd = job
    f = P/"eval"/f"{i}.json"
    assert digest(f)==index["files"][str(i)]
    meta = e.read(f)
    assert digest(Path("prev/eval")/f.name)==c.INDEX["delivery"]["files"][str(i)]
    rec, = [m for m in meta["rows"] if (m["task"],m["arm"],m["seed"])==(task,"sec",sd)]
    file = f.parent/rec["file"]
    assert digest(file)==rec["sha"]
    graph = c.inputs(i)[task][1]
    assert list(topology_keys(graph))==meta["keys"]
    top,co = a.prepare_topology(graph),a.ADAPTER.coordinates(graph)
    with np.load(file) as data:
        # No next-state head, raw proposal outcome or future power enters the calculation.
        xx,yy,zz = [torch.from_numpy(data[k]) for k in ("x","base","actual")]
        assert np.array_equal(top.free.numpy(),data["target"])
        oldroom = np.concatenate([data["start_room"][None],data["actual_room"][:-1]])
        before = torch.from_numpy(oldroom)
        ref = torch.from_numpy(data["pred_room"])
    times = np.zeros(4)
    error = np.zeros(2)
    features,post = [],[]
    required = graph.effective_h_min()[:,None]
    check = i in (0,10) and sd==0
    with track_gga_calls() as meter:
        for j,(x,base,final) in enumerate(zip(xx,yy,zz,strict=True)):
            t0 = perf_counter()
            sol = solve_hazen_williams(co.to_native(x),graph)
            h = sol["H"]-required
            t1 = perf_counter()
            pred = h+preview(graph,top,co,x,base,sol["Q"])
            t2 = perf_counter()
            obj = paths(top,co,sol,x,base,final,h,pred,False)
            t3 = perf_counter()
            corrected = h+preview(graph,top,co,x,final,sol["Q"])
            t4 = perf_counter()
            times += np.diff([t0,t1,t2,t3,t4])
            for k,(field,prior) in enumerate(((h,before),(pred,ref))):
                err = float((field.amin(1)-prior[j])[top.free].abs().max())
                assert err < 1.e-8, (job,j,k,err)
                error[k] = max(error[k],err)
            if check and j==0:
                torch.testing.assert_close(obj,paths(top,co,sol,x,base,final,h,pred,True))
                assert not paths(top,co,sol,x,base,base,h,pred,False).any()
            features.append(obj)
            post.append(corrected.amin(1).masked_fill(~top.free,torch.inf).amin(1))
    assert meter.nominal_calls==15 and meter.n1_calls==meter.other_calls==0
    return job,torch.stack(features).numpy(),torch.stack(post).numpy(),times,error,meter.to_dict()


def main(workers):
    global index
    setup()
    stamp = validate()
    structural()
    index = e.read(P/"evaluated.json")
    with np.load(B/"inputs.npz") as data:
        rows = list(zip(data["panel"],data["task"],data["seed"],data["step"],data["offset"],strict=True))
    jobs = sorted({(int(i),str(task),int(sd)) for i,task,sd,t,r in rows})
    assert len(jobs)==300 and len(set(rows))==33096
    print("STRUCTURE PASS",len(jobs),flush=True)
    for job in ((0,"wide",0),(10,"nominal",0)):
        print("GATE",job,replay(job)[4],flush=True)
    batch = OUT/"replay"
    batch.mkdir(exist_ok=True)
    import json
    token = json.dumps(stamp,sort_keys=True)
    def filename(j):
        return batch/("%d_%s_%d.npz"%j)
    pending = [job for job in jobs if not filename(job).is_file()]
    begin = perf_counter()
    with get_context("fork").Pool(workers) as pool:
        for n,(job,obs,post,tm,err,calls) in enumerate(pool.imap_unordered(replay,pending),1):
            dest = filename(job)
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,stamp=token,features=obs,post=post,seconds=tm,error=err,
                                calls=calls["nominal_calls"],scenarios=calls["total_batch_scenarios"])
            tmp.replace(dest)
            if n%30==0:
                print("REPLAY",n,len(pending),flush=True)
    table,hashes = {},{}
    seconds = np.zeros(4)
    errors = np.zeros(2)
    calls,scenarios = 0,0
    for job in jobs:
        f = filename(job)
        hashes[f.name] = digest(f)
        with np.load(f) as q:
            assert str(q["stamp"])==token
            seconds += q["seconds"]
            errors = np.maximum(errors,q["error"])
            calls += int(q["calls"])
            scenarios += int(q["scenarios"])
            table[job] = (q["features"],q["post"])
    assert calls==4500 and scenarios==72000
    obs = np.stack([table[i,k,s][0][t-1,r] for i,k,s,t,r in rows])
    after = np.asarray([table[i,k,s][1][t-1,r] for i,k,s,t,r in rows])
    assert obs.shape==(33096,4,9) and np.isfinite(obs).all() and np.isfinite(after).all()
    with (OUT/"paths.npz").open("xb") as fp:
        np.savez_compressed(fp,paths=obs,after=after)
    manifest = dict(hashes=stamp,replay=hashes,features=digest(OUT/"paths.npz"),
                    seconds=seconds.tolist(),errors=errors.tolist(),calls=calls,scenarios=scenarios,
                    workers=workers,wall=perf_counter()-begin)
    write_result(OUT/"replayed.json",manifest)
    print("VERIFIED",calls,errors,seconds,flush=True)


if __name__=="__main__":
    main(int(sys.argv[1]))

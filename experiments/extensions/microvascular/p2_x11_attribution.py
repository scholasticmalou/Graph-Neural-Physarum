"""Post-seal finite exchange ledger. Diagnostic counterfactuals are never executed by the policy."""
from concurrent.futures import ProcessPoolExecutor
from p2_x11_panel import (ROOT, X10, SIZES, panel, event_data, graph, ops, read, sha,
                           np, torch, nx, Path, save, write, PH)


OUT=ROOT/"audit"
SCALE=ROOT/"scale"
TOL=1.e-6
assert sha(SCALE/"complete.json")=="11021705396ab365e3bdf43a0c9e6fa98c60e0d1d194e7a94fbd51a5623be2c2"
assert sha(ROOT/"placement/complete.json")=="9b292984d543b0abb108da26cf4fa388bd5f153be88007250c564aed61f7a78e"


def frozen(tag,seed,side):
    g,info=panel(tag)
    occ=None
    graph_ids=torch.arange(g["D"].batch_size)
    if side=="event":
        net,occ,graph_ids=event_data(g["D"],info)
    else:
        net=g[side]
    if isinstance(tag,int):
        key=f"{tag}_err_{seed}"
        source=SCALE/(key+"_"+side+".npz")
        proof=source.with_suffix(".json")
        assert sha(proof)==read(SCALE/"complete.json")["jobs"][key][side]
        assert sha(source)==read(proof)["digest"]
    else:
        key=f"sq{seed}"
        part="e_event_"+tag+"_D"
        source=X10/key/(part+".npz")
        proof=X10/key/"manifest.json"
        assert sha(proof)==read(X10/"sealed.json")["jobs"][key]
        assert sha(source)==read(proof)["raw"][part]["hash"]
    return net,occ,graph_ids,info,source


def pressure_credit(g,u,v,index):
    # Endpoint expansion of the same finite change, not a single local derivative.
    flow=ops.Flow(g)
    pos=torch.arange(g.batch_size)
    q0,q1=u["Q"][pos,index],v["Q"][pos,index]
    qdiff=q1.abs()-q0.abs()
    assert (qdiff<0).all()
    unit=torch.zeros_like(u["Q"])
    unit[pos,index]=qdiff/(q1-q0)
    d0,d1=flow.drop(u["P"]),flow.drop(v["P"])
    diff=v["G"]-u["G"]
    def endpoint(G,dp):
        value=flow.transpose(G,unit,True)*(diff*dp)
        torch.testing.assert_close(value.sum(1),qdiff,rtol=1.e-7,atol=1.e-8)
        return value
    return endpoint(v["G"],d0),endpoint(u["G"],d1)


def distance_groups(g,j,i):
    net=graph(g,j)
    edges=g.edge_index[j].T.tolist()
    hops=nx.multi_source_dijkstra_path_length(net,edges[i],weight=None)
    dist=torch.tensor([min(hops[a],hops[b]) for a,b in edges])
    return dist


def group_fields(first,second,dist,i,short):
    a=first.numpy()
    b=second.numpy()
    far=dist.numpy()>=3
    out={}
    for k,value in (("post",a),("pre",b)):
        out[k+"_self"]=float(value[i])
        out[k+"_near"]=float(value[~far].sum()-value[i])
        out[k+"_far"]=float(value[far].sum())
        out[k+"_net"]=float(value.sum())
        out[k+"_adverse"]=float(np.maximum(0,-value[far]).sum())
    worse=max(out["post_far"],out["pre_far"])
    out.update(far_bad=bool(worse<-1.e-10),far_size=bool(worse<-short-1.e-10),
               far_major=bool(max(out["post_far"]-.5*out["post_net"],
                                  out["pre_far"]-.5*out["pre_net"])<-1.e-10))
    return out


@torch.no_grad()
def inspect(job):
    torch.set_num_threads(1)
    tag,seed,side=job
    g,occ,ids,meta,source=frozen(tag,seed,side)
    name=f"{tag}_{seed}_{side}"
    path=OUT/(name+".json")
    code=sha(Path(__file__))
    if path.exists():
        assert read(path)["code"]==code and read(path)["source"]==sha(source)
        return name,sha(path)
    with np.load(source) as z:
        arrays={k:torch.from_numpy(z[k]) for k in
              ("x","Q","P","G","source","full","credit","theta","weight","ok","qmin","tgt")}
    ok=arrays["ok"]
    first=ok[:-1]&~ok[1:]
    idx=first.any(0).nonzero().ravel()
    exits=[]
    count=dict(rhs=0,grid=0)
    if len(idx):
        p=torch.arange(len(idx))
        t=first[:,idx].long().argmax(0)
        net=g.slice(idx)
        mask=None if occ is None else occ[idx]
        at=lambda k:arrays[k][t,idx]
        start={k:at(k) for k in ("x","P","Q","G")}
        end={k:arrays[k][t+1,idx] for k in start}
        floor=net.q_min_capillary
        targets=net.edge_mask&net.capillary_mask
        scale=floor.clamp_min(.1)
        before=(start["Q"].abs()-floor)/scale
        fail=targets&((floor-end["Q"].abs())>TOL)
        worst=((floor-end["Q"].abs())/scale).masked_fill(~fail,-torch.inf).argmax(1)
        assert fail.any(1).all()
        src,f,theta,credit=map(at,("source","full","theta","credit"))
        torch.testing.assert_close(ops.allocate(src,f,credit,theta,soft=True),
                                   end["x"],rtol=0.,atol=2.e-12)
        with ops.count() as counter:
            c1,c2=pressure_credit(net,start,end,worst)
        assert counter["all_systems"]==2*len(idx)
        count["rhs"]=counter["all_systems"]
        power=lambda w:(w["Q"]*ops.Flow(net).drop(w["P"])).sum(1)*ops.POWER
        px,py=power(start),power(end)
        solution=[end["Q"]]
        watts=[py]
        with ops.count() as counter:
            for alpha in np.linspace(0.,1.,11):
                y=ops.allocate(src,f,credit,torch.full_like(theta,float(alpha)),soft=True)
                net.coordinates().require_feasible(y)
                r=ops.solve(net,net.coordinates(),y,mask)
                solution.append(r["Q"])
                watts.append(r["dissipation"]*ops.POWER)
        count["grid"]=counter["all_systems"]
        assert count["grid"]==11*len(idx)
        powergrid=torch.stack(watts)
        qgrid=torch.stack(solution)
        safe=~targets[None]|((floor[None]-qgrid.abs())<=TOL)
        good=safe.all(2)
        assert not good[0].any()
        extra=write(path.with_suffix(".npz"),dict(idx=idx,t=t,target=worst,theta=theta,px=px,
            watts=powergrid,q=qgrid,targets=targets,floor=floor,pre=c2,post=c1))
        for j,k in enumerate(idx.tolist()):
            i=int(worst[j])
            dist=distance_groups(net,j,i)
            short=float(floor[j,i]-TOL-end["Q"][j,i].abs())
            contribution=group_fields(c1[j],c2[j],dist,i,short)
            saved=good[:,j]
            a0=int(ids[k])
            sign=lambda v:float(v[j,i])
            new=sign(end["x"])
            weight=at("weight")[j]
            inc=(new>sign(start["x"])+1.e-12 and sign(end["G"])>sign(start["G"]))
            level="safe" if saved.any() else ("conflict" if safe[:,j].any(0).all() else "uncovered")
            exits.append(dict(tag=tag,seed=seed,side=side,idx=k,parent=a0,graph=meta["keys"][a0],t=int(t[j]),
               i=i,bad=int(fail[j].sum()),phase=level,all_safe=int(saved.sum()),any_target=int(safe[:,j,i].any()),
               efficient=int((saved&(powergrid[:,j]<=py[j]*(1+1.e-10))).any()),
               below_start=int((saved&(powergrid[:,j]<=px[j]*(1+1.e-10))).any()),
               missing=int((~safe[:,j].any(0)).sum()),max_cover=int((safe[:,j]&targets[j]).sum(1).max()),
               theta=float(theta[j]),active=int((before[j,targets[j]]<.02).sum()),
               selected=float(weight[i]),effective=float(1/weight.square().sum()),inc=inc,
               top=bool(max(sign(src),sign(f))-new<=1.e-12),short=short,
               loss=sign(start["Q"].abs()-end["Q"].abs()),**contribution))
    else:
        extra=None
    save(path,dict(code=code,source=sha(source),detail=extra,count=count,exits=exits))
    print(name,len(exits),"exits",flush=True)
    return name,sha(path)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    assert not (OUT/"complete.json").exists()
    jobs=[(n,s,c) for n in SIZES for s in (0,1) for c in ("D","N","event")]
    jobs.extend((n,s,"event") for n in ("id_24","ood_42") for s in (0,1))
    with ProcessPoolExecutor(5) as pool:
        files=dict(pool.map(inspect,jobs))
    save(OUT/"complete.json",dict(code=sha(Path(__file__)),jobs=files))
    print("AUDIT",sha(OUT/"complete.json"))

"""X7: independently check the archived fields, extract current-time probe tensors."""
from pathlib import Path

import numpy as np
import torch

from p2_trace_blocks import (OUT,JOBS,SPLITS,X5,read,save,sha,ops,models,digests)
from p2_trace_run import signature,data,old_label


def maxdiff(x,y):
    return float((abs(x-y)/(1.+abs(y))).max())


def sigmoid(x):
    return np.exp(-np.logaddexp(-x,0.))


def check_physics(g,occ,raw):
    x,q,p,G=[raw[k] for k in ("x","Q","P","G")]
    chart=g.coordinates()
    for row in torch.from_numpy(x).transpose(0,1):
        chart.require_feasible(row)
    d=torch.stack([chart.to_native(y) for y in torch.from_numpy(x).transpose(0,1)])
    d=torch.where(occ[None],(d*.05).clamp_min(1.5),d)
    law,_=ops.physics.conductance_nl_min_mmhg(d,g.lengths,g.hematocrit,g.edge_mask,in_vivo=g.in_vivo)
    np.testing.assert_allclose(law.transpose(0,1).numpy(),G,rtol=1.e-10,atol=1.e-10)
    b,e,t=len(g.edge_mask),g.edge_mask.size(1),g.node_mask.size(1)
    idx=g.edge_index.numpy()
    A=np.zeros((b,e,t))
    graph=np.arange(b)[:,None]
    edge=np.arange(e)[None]
    A[graph,edge,idx[:,0]]+=1.
    A[graph,edge,idx[:,1]]-=1.
    dp=p@A.transpose(0,2,1)
    np.testing.assert_allclose(G*dp,q,rtol=1.e-10,atol=1.e-10)
    residual=np.where(g.fixed_mask.numpy()[:,None],p-g.bc_pressure.numpy()[:,None],q@A-g.node_inflow.numpy()[:,None])
    assert abs(residual).max()<1.e-8
    power=(q*dp).sum(-1)*ops.POWER
    np.testing.assert_allclose(raw["power"],power,rtol=1.e-10,atol=1.e-10)
    target=raw["target"][:,None]
    gap=np.where(target,np.maximum(raw["floor"][:,None]-abs(q),0.),0.)
    assert np.array_equal(raw["ok"],gap.max(-1)<=1.e-6)
    r=np.log1p((np.maximum(gap[:,1:]-1.e-6,0.)/np.maximum(.1,raw["floor"][:,None])).max(-1))
    energy=np.log(power[:,1:]/power[:,:1])
    np.testing.assert_allclose(raw["rho"],r,rtol=1.e-9,atol=1.e-11)
    delta=np.log1p(.02); eps=delta/15
    suffix=lambda a:np.cumsum(a[:,::-1],axis=1)[:,::-1]
    onset=np.exp(-eps*np.log1p(suffix(np.expm1(r/eps)))/delta)
    pi=np.diff(onset,axis=1,prepend=0.,append=1.)
    value=np.arange(15)+sigmoid(suffix(energy)/np.arange(15,0,-1))
    objective=(pi[:,:15]*value).sum(1)+pi[:,-1]*(15+r.mean(1)/(1+r.mean(1)))
    np.testing.assert_allclose(raw["loss"],objective,atol=1.e-10,rtol=1.e-10)
    tv=lambda a,b:abs(a-b).sum(-1)/2
    proposal=tv(raw["source"],raw["full"])
    np.testing.assert_allclose(tv(raw["source"],x[:,1:]),raw["theta"]*proposal,rtol=0,atol=4.e-12)
    np.testing.assert_allclose(tv(raw["full"],x[:,1:]),(1-raw["theta"])*proposal,rtol=0,atol=4.e-12)
    return float(abs(residual).max())


def check_features(raw,nets,mode):
    allitems=raw["features"]
    mask=raw["target"][:,None]
    current=np.where(mask,(abs(raw["Q"][:,:15])-raw["floor"][:,None])/np.maximum(raw["floor"][:,None],.1),0.)
    np.testing.assert_allclose(allitems[...,0],current,rtol=0,atol=1.e-10)
    np.testing.assert_allclose(allitems[:,1:,:,1],np.diff(current,axis=1),atol=1.e-10,rtol=0.)
    assert not allitems[:,0,:,1].any()
    for j,k in enumerate(("qs","qf"),2):
        pred=np.where(mask,(abs(raw[k])-raw["floor"][:,None])/np.maximum(raw["floor"][:,None],.1),0.)
        np.testing.assert_allclose(allitems[...,j],pred,rtol=0.,atol=1.e-10)
    np.testing.assert_allclose(raw["weight"].sum(-1),1.,rtol=0.,atol=2.e-12)
    actual={}
    for suffix,net in zip(("z","p"),nets[1:]):
        params={k:v.numpy() for k,v in net.state_dict().items()}
        def mlp(z,key):
            affine=z@params[key+".weight"].T+params[key+".bias"]
            return affine*sigmoid(affine)
        vals=allitems/np.hypot(allitems,params["scales"])
        encoder=mlp(vals,"object.0")
        mu=(encoder*raw["weight"][...,None]).sum(2)
        a=np.stack((raw["gain"],raw["B"]),-1)
        joint=np.concatenate([mu,a/np.hypot(a,[.05,.01])],-1)
        vec=mlp(joint,"merge.0")
        logit=(vec@params["merge.2.weight"].T+params["merge.2.bias"])[...,0]
        for name,val in (("pooled",mu),("encoded",encoder),("joint",joint),("feature",vec),("value",logit)):
            field=suffix+"_"+name
            actual[field]=maxdiff(raw[field],val)
        if suffix==mode:
            actual["dose"]=maxdiff(raw["theta"],sigmoid(logit))
    assert max(actual.values())<1.e-9
    return actual


def at_entry(raw,case):
    ok=raw["ok"]
    when=np.where(ok.any(1),ok.argmax(1),16)
    live=when<15
    rows=np.flatnonzero(live)
    j=when[rows]
    at=lambda name:raw[name][rows,j]
    target=raw["target"][rows]
    margin=at("features")[...,0]
    mincap=np.where(target,margin,np.inf).min(1)
    select=target&(margin<=mincap[:,None]+1.e-12)
    a=select/select.sum(-1,keepdims=True)
    b=target/target.sum(-1,keepdims=True)
    cat=lambda *xs:np.concatenate(xs,axis=-1)
    def read_edge(x):
        worst=np.einsum("be,bed->bd",a,x)
        mean=np.einsum("be,bed->bd",b,x)
        std=np.sqrt(np.maximum(0.,np.einsum("be,bed->bd",b,(x-mean[:,None])**2)))
        return cat(worst,mean,std)
    ends=raw["ends"][rows]
    def from_node(v):
        s,t=[v[np.arange(len(rows))[:,None],i] for i in ends.transpose(1,0,2)]
        return cat((s+t)*.5,abs(s-t))
    aux=np.stack([at("gain"),at("B")],-1)
    item=at("features")
    bounded=item/np.hypot(item,[.20,.05,.20,.20,.05,.05])
    # Critically, region extraction uses only *current* minimum margin, never
    # a future failing target or an acceptance-head weight for earlier blocks.
    physical=read_edge(cat(at("m_raw_edge")[...,:5],from_node(at("m_raw_node")[...,:4]),margin[...,None]))
    cols={"time":j[:,None].astype(float),"min_now":mincap[:,None],"global":at("m_four"),
          "broadcast":at("m_broadcast"),"physical":physical,
          "path":read_edge(cat(at("m_path_edge"),from_node(at("m_path_node")))),
          "bound_scores":read_edge(cat(at("m_common"),at("m_contrast"),at("m_openness"),at("m_joint")))}
    for name in ("edge0","edge1","edge2","gru_in","prev","reset","retain","candidate","current"):
        cols[name]=read_edge(at("m_"+name))
    x=at("x")
    s,f=at("source"),at("full")
    item_weights=at("weight")
    min_forecast=np.where(target[:,:,None],item[...,2:4],np.inf).min(1)
    cols.update(proposal=cat(read_edge(np.stack([x,s-x,f-x,f-s],-1)),aux),
        forecast_min=cat(mincap[:,None],min_forecast),
        min_f=min_forecast[:,1:],min_s=min_forecast[:,:1],
        six=read_edge(item),bounded=read_edge(bounded),aux=aux,
        now_trend=read_edge(item[...,:2]),no_trend=read_edge(item[...,[0,2,3,4,5]]),
        trend=read_edge(item[...,1:2]),weighted_six=np.einsum("be,bed->bd",item_weights,bounded),
        critical=np.einsum("be,bed->bd",a,item),
        weights=cat(1./np.sum(item_weights**2,1,keepdims=True),
                    item_weights.max(1,keepdims=True),(item_weights*a).sum(1,keepdims=True)))
    for tag in ("z","p"):
        cols[tag+"_encoded"]=read_edge(at(tag+"_encoded"))
        for feature in ("pooled","joint","feature"):
            cols[tag+"_"+feature]=at(tag+"_"+feature)
        cols[tag+"_value"]=at(tag+"_value")[:,None]
    cols["six_aux"]=cat(cols["six"],aux)
    cols["no_trend_aux"]=cat(cols["no_trend"],aux)
    cols["no_forecast_aux"]=cat(cols["now_trend"],at("B")[:,None])
    assert all(len(v)==len(rows) and np.isfinite(v).all() and v.ndim==2 for v in cols.values())
    return cols,dict(cases=case[rows],tau=j,row=rows,step_dose=at("theta"),
        ok=ok[rows],min0=raw["m0"][rows],min_s=raw["ms"][rows],min_f=raw["mf"][rows],
        accept=raw["theta"][rows],shadow=raw["p_value"][rows],
        future_loss=raw["loss"][rows],traced=raw["ok"])

def pack(key,directory,meta):
    groups=data(key)
    nets=models(key,"cpu")
    assert digests(nets)==meta["stamp"]["weights"]
    full={}
    summary={}
    for split,h in meta["files"].items():
        path=OUT/key
        entry=path/(split+".json")
        assert sha(entry)==h
        config=read(entry)
        graph,occ,tags,idx=groups[split]
        assert np.array_equal(tags,config["cases"]) and np.array_equal(idx,config["idx"])
        assert all(sha(path/f)==v for f,v in config["files"].items())
        log={}
        for pol in ("z","p"):
            with np.load(path/(split+"_"+pol+".npz")) as source:
                raw={k:source[k] for k in source.files}
            err=check_physics(graph,occ,raw)
            feat=check_features(raw,nets,pol)
            table,details=at_entry(raw,tags)
            pre=split+"/"+pol+"/"
            full.update({pre+"f/"+k:v for k,v in table.items()})
            full.update({pre+"d/"+k:v for k,v in details.items()})
            full[pre+"d/trajectory"]=raw["theta"]
            full[pre+"d/power"]=raw["power"]
            log[pol]=dict(max_residual=err,rebuild=feat,n=len(details["tau"]))
            if pol=="z":
                ids=details["row"]
                t=details["tau"]
                if split in SPLITS:
                    with np.load(path/(split+"_pair.npz")) as alt:
                        ng=graph.batch_size
                        res=check_physics(graph.slice(torch.arange(ng).repeat(2)),occ.repeat(2,1),alt)
                        assert not np.any(alt["theta"][ids,t]!=.49)
                        assert not np.any(alt["theta"][ids+ng,t]!=.51)
                        log["sides"]=res
                        full[pre+"d/scores"]=np.stack((alt["loss"][ids],raw["loss"][ids],alt["loss"][ids+ng]),1)
                        full[pre+"d/outcomes"]=np.stack((alt["ok"][ids],raw["ok"][ids],alt["ok"][ids+ng]),1)
                else:
                    base=X5/("b_"+key)
                    with np.load(base/"one.npz") as orig:
                        selected=idx[ids]
                        acts=np.stack((t+1,t*0,t+16),1)
                        full[pre+"d/scores"]=orig["time"][selected[:,None],acts]
                        full[pre+"d/outcomes"]=orig["ok"][selected[:,None],acts]
                        assert np.array_equal(full[pre+"d/outcomes"][:,1],details["ok"])
                np.testing.assert_allclose(full[pre+"d/scores"][:,1],details["future_loss"],atol=1.e-6,rtol=1.e-7)
            del raw
        summary[split]=dict(receipt=config,checks=log)
        print(key,split,"entries",log["z"]["n"],log["p"]["n"],flush=True)
    item=directory/(key+".npz")
    np.savez_compressed(item,**full)
    return dict(data=sha(item),details=summary)


def main(key):
    torch.set_num_threads(1)
    stamp=read(OUT/"done.json")
    assert stamp["lock"]==signature()
    folder=OUT/"extract"
    folder.mkdir(exist_ok=True)
    jobs=stamp["jobs"]
    assert set(jobs)==set(JOBS)
    file=folder/(key+".json")
    assert not file.exists()
    save(file,dict(done=sha(OUT/"done.json"),script=sha(Path(__file__)),pack=pack(key,folder,jobs[key])))
    print("CHECKED",key,sha(file),flush=True)


if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    todo=[key for key in JOBS if not (OUT/"extract"/(key+".json")).exists()]
    with ProcessPoolExecutor(max_workers=2,mp_context=get_context("spawn")) as pool:
        list(pool.map(main,todo))
    entries={}
    for key in JOBS:
        file=OUT/"extract"/(key+".json")
        content=read(file)
        assert content["done"]==sha(OUT/"done.json") and content["script"]==sha(Path(__file__))
        assert content["pack"]["data"]==sha(file.with_suffix(".npz"))
        entries[key]=sha(file)
    save(OUT/"extract/verified.json",dict(entries=entries,script=sha(Path(__file__)),source=sha(OUT/"done.json")))
    print("VERIFY",sha(OUT/"extract/verified.json"))

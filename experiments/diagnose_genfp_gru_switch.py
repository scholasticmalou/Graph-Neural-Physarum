"""Frozen hidden-state and gate interventions on Stage L and D2."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

import diagnose_genfp_linear_switch as lin
from genfp_water_d2 import (ADAPTER, CAP, ROOT, TOL, Prefix, cap, damaged, load_graphs, tv)
from run_genfp_water_d2 import fields, propose
from run_neural_physarum_v2 import _chart, _score, _write_json
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file, sha256_tensors
from src.genfp_rollout import run_genfp
from src.neural_physarum_v2 import rollout, uniform_native_shares
from src.physical_observables import prepare_topology
from train_genfp_linear_switch import load_trained, ARCHIVE_HASH
from train_genfp_water_w1_dual import archived_model, water_score


D2_HASH = "554b994caab8862b3032b39eeaf7aaa9863c01cce37a21c3d6fb337683465372"
OUT = Path("out")


def gates(cell,u,h):
    ir,iz,inn=F.linear(u,cell.weight_ih,cell.bias_ih).chunk(3,-1)
    hr,hz,hn=F.linear(h,cell.weight_hh,cell.bias_hh).chunk(3,-1)
    r,z=(ir+hr).sigmoid(),(iz+hz).sigmoid()
    n=(inn+r*hn).tanh()
    return dict(r=r,z=z,n=n,carry=z*h,write=(1-z)*n)


def readout(model,h,mask):
    bound=getattr(model,"max_action",3.)
    return (bound*model.readout(h).squeeze(-1).tanh()).masked_fill(~mask,0.)


def call(model,policy,obs,top,chart,x,h):
    capture=[]
    hook=model.memory.register_forward_hook(lambda _,args,out:capture.append((args,out)))
    try:
        a,v=policy(obs,top,h,chart,x,x)
    finally:
        hook.remove()
    ((inp,prev),actual),=capture
    g=gates(model.memory,inp,prev)
    torch.testing.assert_close(g["carry"]+g["write"],actual,atol=2e-14,rtol=1e-12)
    torch.testing.assert_close(readout(model,v,top.edge_mask),a,atol=2e-14,rtol=1e-12)
    return a,v,{k:t.reshape_as(v) for k,t in dict(g,u=inp,h=prev).items()}


def gate_stats(model,gate,valid,ref=None):
    count=valid.sum(-1)
    def avg(t):
        s=t.mean(-1) if t.ndim==3 else t
        return (s*valid).sum(-1)/count
    def centered(t):
        return (t-avg(t)[:,None])*valid
    def rms(t):
        return avg(t.square()).sqrt()
    def logit(t):
        return centered(F.linear(t,model.readout.weight).squeeze(-1))
    c,w=map(lambda k:logit(gate[k]),("carry","write"))
    stats={"h_rms":rms(gate["h"]),"carry_logit_rms":rms(c),"write_logit_rms":rms(w),
           "carry_write_cos":avg(c*w)/(rms(c)*rms(w)).clamp_min(1e-30)}
    for k in ("r","z"):
        stats[k]=avg(gate[k])
        stats[k+"_low"]=avg((gate[k]<.1).double())
        stats[k+"_high"]=avg((gate[k]>.9).double())
    if ref is not None:
        a,b=gate["carry"]+gate["write"],ref["carry"]+ref["write"]
        stats.update(hidden_gap=rms(a-b),logit_gap=rms(logit(a-b)),
                     z_change=avg((gate["z"]-ref["z"]).abs()),r_change=avg((gate["r"]-ref["r"]).abs()))
    return stats


def replay(model,graph,history,water):
    chart=ADAPTER.coordinates(graph) if water else _chart(graph)
    top=prepare_topology(graph)
    policy=model.bind_graph(graph,top) if water else model
    def see(s):
        return fields(graph,chart,top,s) if water else lin.fields(model,chart,top,graph,s)
    h=stationary=None
    end=see(history[-1])
    for state in history[:-1]:
        _,h,last=call(model,policy,see(state),top,chart,state,h)
        _,stationary=policy(end,top,stationary,chart,history[-1],history[-1])
    return h,stationary,gate_stats(model,last,top.edge_mask)


def study(model,new,chart,x,h,static,water,key):
    top=prepare_topology(new)
    valid=top.edge_mask & (chart.upper>chart.lower)
    policy=model.bind_graph(new,top) if water else model
    def see(s):
        return fields(new,chart,top,s) if water else lin.fields(model,chart,top,new,s)
    def score(s):
        chart.require_feasible(s)
        if water:
            q=water_score(s,chart,new,ADAPTER)
            return torch.stack([q["total"],q["nom_max_deficit"],q["nom_diss_kw"]],-1)
        total,fallback=_score(s,new,chart)
        assert not fallback
        return total[:,None]
    current=x
    remain=x.new_full((len(x),),CAP)
    baseline=h
    other=None
    logs,stats=[],[]
    for step in range(1 if OUT.name=="common" else 5):
        obs=see(current)
        a,after,g=call(model,policy,obs,top,chart,current,baseline)
        b,bafter,r=call(model,policy,obs,top,chart,current,other)
        torch.testing.assert_close(g["u"],r["u"],atol=0.,rtol=0.)
        stats.append(gate_stats(model,g,valid,r))
        logs.append((remain>1e-12).tolist())
        if step==0:
            # Mean and residual over movable edges only; locked context is not a decision.
            mean=(h*valid[...,None]).sum(1,keepdim=True)/valid.sum(-1)[:,None,None]
            actions={"keep":a,"reset":b,
                     "no_copy":readout(model,g["write"],top.edge_mask),
                     "copy_only":readout(model,r["write"]+r["z"]*h,top.edge_mask)}
            for label,value in (("mean",mean.expand_as(h)),("residual",h-mean),("stationary",static)):
                actions[label]=policy(obs,top,value.contiguous(),chart,x,x)[0]
            if OUT.name!="common":
                torch.save({"valid":valid,**{k:v.float() for k,v in g.items()},
                            "reset_output":bafter.float(),"action":a,"reset_action":b},OUT/(key+".pt"))
        y=cap(current,propose(current,a,chart),remain)
        remain-=tv(current,y)
        current,baseline,other=y,after,bafter
        if not (remain>1e-12).any():
            break
    result=[{"steps":[],"raw":{},"matched":{},"start":s} for s in score(x).tolist()]
    for live,t in zip(logs,stats,strict=True):
        for i,row in enumerate(result):
            if live[i]:
                row["steps"].append({k:float(v[i]) for k,v in t.items()})
    proposals={label:cap(x,propose(x,a,chart),CAP) for label,a in actions.items()}
    if OUT.name=="common":
        labels=("keep","reset","no_copy","mean","residual","copy_only")
        amount=torch.stack([tv(x,proposals[k]) for k in labels]).amin(0)
        assert (amount>1e-12).all()
        for k in labels:
            y=cap(x,proposals[k],amount)
            torch.testing.assert_close(tv(x,y),amount,atol=1e-12,rtol=0.)
            for i,s in enumerate(score(y).tolist()):
                result[i].setdefault("common",{})[k]=[float(amount[i]),*s]
        for k in ("keep","reset"):
            for i,s in enumerate(score(proposals[k]).tolist()):
                result[i]["raw"][k]=[float(tv(x,proposals[k])[i]),*s]
        return result
    for label,y in proposals.items():
        for i,s in enumerate(score(y).tolist()):
            result[i]["raw"][label]=[float(tv(x,y)[i]),*s]
        if label=="keep":
            continue
        common=torch.minimum(tv(x,y),tv(x,proposals["keep"]))
        for fraction in ((1.,1/64) if label=="reset" else (1.,)):
            amount=common*fraction
            matched=[cap(x,v,amount) for v in (proposals["keep"],y)]
            for v in matched:
                torch.testing.assert_close(tv(x,v),amount,atol=1e-12,rtol=0.)
            pair=[score(v).tolist() for v in matched]
            for i,row in enumerate(result):
                row["matched"][label if fraction==1. else "tiny"]=[float(amount[i]),pair[0][i],pair[1][i]]
    return result


def water_job(key,graph,models,source,manifest):
    evfile=ROOT/"events"/(key+".json")
    assert sha256_file(evfile)==manifest["hashes"]["events/"+key+".json"]
    frozen=json.loads(evfile.read_text())
    assert frozen["graph"]==batch_fingerprint(graph)
    archive=ROOT/"results"/(key+".json")
    assert sha256_file(archive)==source["result_sha256"][key]
    ref=json.loads(archive.read_text())["rows"]
    history=torch.tensor(frozen["history"],dtype=torch.float64).unsqueeze(1)
    ids=torch.tensor([e["pipe"] for e in frozen["events"]])
    x=history[-1].expand(len(ids),-1)
    chart,live,_,_=damaged(graph,x,ids)
    rows=[]
    for seed,model in enumerate(models):
        h,static,last=replay(model,graph,history,True)
        batch=study(model,live,chart,x,h.expand(len(x),-1,-1).contiguous(),
                    static.expand(len(x),-1,-1).contiguous(),True,key+f"_{seed}")
        for row,r in zip(batch,ref,strict=True):
            row.update(key=key,pipe=r["pipe"],group=r["group"],seed=seed,
                       previous={k:float(s) for k,s in last.items()})
            for arm in ("keep","reset"):
                p=r[arm+str(seed)]["path"][1]
                expected=[p["move"],p["nom_obj"],p["nom_max_deficit"],p["nom_diss_kw"]]
                torch.testing.assert_close(torch.tensor(row["raw"][arm],dtype=torch.float64),
                                           torch.tensor(expected,dtype=torch.float64),rtol=1e-8,atol=1e-7)
        rows.extend(batch)
    _write_json(OUT/(key+".json"),rows)


def unit_prefix(graph):
    class LinearPrefix(Prefix):
        def evaluate_for_update(self,x,g,**kwargs):
            result=lin.ADAPTER.evaluate_for_update(x,g,**kwargs)
            self.candidates[self.trials]=x
            return result
    prefix=LinearPrefix()
    prefix.coordinates=lin.ADAPTER.coordinates
    run=run_genfp(prefix,graph,uniform_native_shares(_chart(graph)),steps=lin.PREFIX,
                  candidate_solver=prefix.proposal)
    past=[prefix.candidates[0]]
    idx=0
    for step in run.trace:
        idx+=step.trials
        if step.status=="accepted":
            past.append(prefix.candidates[idx])
    assert torch.equal(past[-1],run.last.shares)
    return past


def linear_job(seed):
    assert sha256_file(Path("linear.json"))==ARCHIVE_HASH
    archived=json.loads(Path("linear.json").read_text())["rows"]
    base=lin.load_model(Path("sparse"),seed)
    trained,_=load_trained(Path("sparse"),Path("arms"),seed)
    rows=[]
    for n,s in lin.SPECS:
        batch=lin.generate_delaunay_dataset(8,n,n,regime=lin.TASK["regime"],seed=s,
                         num_scenarios=lin.recommended_fullcover_scenarios(n),dtype=torch.float64)
        for i in range(8):
            a=batch.slice(slice(i,i+1))
            b,_=lin.switch_demands(a)
            for direction,old,new in (("A_to_B",a,b),("B_to_A",b,a)):
                ref=next(r for r in archived if (r["n"],r["index"],r["direction"],r["seed"])==(n,i,direction,seed))
                assert ref["old"]==batch_fingerprint(old) and ref["new"]==batch_fingerprint(new)
                chart=_chart(old)
                own=rollout(base,chart,old,steps=lin.PREFIX).shares
                for name,model,hist in (("original",base,own),("unit",base,unit_prefix(old)),
                                        ("switch",trained["switch"],own),("static",trained["static"],own)):
                    key=f"L_{n}_{i}_{direction}_{seed}_{name}"
                    h,static,last=replay(model,old,hist,False)
                    row,=study(model,new,chart,hist[-1],h,static,False,key)
                    row.update(key=key,group=name,seed=seed,previous={k:float(v) for k,v in last.items()})
                    if name=="original":
                        for arm in ("keep","reset"):
                            assert abs(row["raw"][arm][1]/ref[arm]["cost"][1]-1)<1e-8
                    rows.append(row)
    _write_json(OUT/f"L_{seed}.json",rows)


@torch.no_grad()
def main():
    global OUT
    p=argparse.ArgumentParser()
    p.add_argument("--common",action="store_true")
    p.add_argument("domain",choices=["water","linear"])
    p.add_argument("index",type=int)
    args=p.parse_args()
    if args.common:
        OUT=Path("common")
    torch.set_num_threads(1)
    enable_strict_determinism(11)
    if args.domain=="linear":
        linear_job(args.index)
    else:
        assert sha256_file(ROOT/"frozen.json")==D2_HASH
        manifest=json.loads((ROOT/"frozen.json").read_text())
        assert sha256_file(ROOT/"graphs.pt")==manifest["hashes"]["graphs.pt"]
        summary=ROOT/"GENFP_WATER_D2_2026-12-12.json"
        assert sha256_file(summary)=="c2cff85f53a180fabdba0800c5b89eeecf0cdcd32369b4db101b264541ac7f42"
        source=json.loads(summary.read_text())
        models=[archived_model(Path("archived_w1"),"probe",s,"cpu",dual=False) for s in (0,1)]
        before=[sha256_tensors(m.state_dict()) for m in models]
        for key,g in list(load_graphs().items())[args.index::16]:
            water_job(key,g,models,source,manifest)
            print(key,flush=True)
        assert before==[sha256_tensors(m.state_dict()) for m in models]
    print("verified",args.domain,args.index,flush=True)


if __name__=="__main__":
    main()

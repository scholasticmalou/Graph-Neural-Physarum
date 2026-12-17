"""Post-hoc T2 local attribution. Cross only previously realized x1 and h1."""

from pathlib import Path
import argparse
import torch

from run_genfp_gru_transfer import (lin, load_trained, _chart, rollout, replay, prepare_topology,
                                    read, close, _write_json, enable_strict_determinism,
                                    ROOT, load_graphs, history_state, damaged, archived_model, tv, first_write)
from genfp_water_d2 import cap, CAP, ADAPTER
from run_genfp_water_d2 import propose, fields, water_score


def cross(model,graph,chart,x,h,water):
    top=prepare_topology(graph)
    policy=model.bind_graph(graph,top) if water else model
    def see(y):
        return fields(graph,chart,top,y) if water else lin.fields(model,chart,top,graph,y)
    obs=see(x)
    with first_write(model,h):
        aw,hw=policy(obs,top,h,chart,x,x)
    ar,hr=policy(obs,top,None if water else h,chart,x,x)
    result=[{} for _ in range(len(x))]
    for row,action in (("w",aw),("r",ar)):
        y=cap(x,propose(x,action,chart),CAP)
        remaining=(CAP-tv(x,y)).clamp_min(0.)
        oz=see(y)
        for col,state in (("w",hw),("r",hr)):
            a,_=policy(oz,top,state,chart,y,x)
            z=cap(y,propose(y,a,chart),remaining)
            chart.require_feasible(z)
            assert (tv(y,z)<=remaining+1e-12).all()
            if water:
                q=water_score(z,chart,graph,ADAPTER)
                scores=torch.stack((q["nom_diss_kw"],q["nom_max_deficit"]),-1).tolist()
            else:
                scores=[[lin.check_score(z,graph,chart)]]
            for i,r in enumerate(result):
                r[row+col]=scores[i]
                r[row+"_free"]=bool(remaining[i]>1e-12)
    return result


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("shard",type=int)
    s=parser.parse_args().shard
    torch.set_num_threads(1)
    enable_strict_determinism(11)
    table=[]
    if s<2:
        trained,_=load_trained(Path("sparse"),Path("arms"),s)
        model=trained["switch"]
        refs=read(f"paths/L_{s}.json")
        for n,seed in lin.SPECS:
            batch=lin.generate_delaunay_dataset(8,n,n,regime=lin.TASK["regime"],seed=seed,
                num_scenarios=lin.recommended_fullcover_scenarios(n),dtype=torch.float64)
            for r in refs:
                if r["model"]!="switch" or r["n"]!=n:
                    continue
                i=r["index"]
                a=batch.slice(slice(i,i+1))
                b,_=lin.switch_demands(a)
                old,new=(a,b) if r["direction"]=="A_to_B" else (b,a)
                past=torch.tensor(r["keep"]["states"][0],dtype=torch.float64)[None]
                chart=_chart(old)
                prefix=rollout(lin.load_model(Path("sparse"),s),chart,old,steps=lin.PREFIX).shares
                close(prefix[-1],past)
                h,_,_=replay(model,old,prefix,False)
                q,=cross(model,new,chart,past,h,False)
                close(q["ww"][0],r["write"]["cost"][2])
                close(q["rr"][0],r["keep"]["cost"][2])
                table.append(dict(key=f"L_{n}_{i}",seed=s,direction=r["direction"],**q))
    models=[archived_model(Path("archived_w1"),"probe",i,"cpu",dual=False) for i in (0,1)]
    for key,g in list(load_graphs().items())[s::12]:
        ref=read(ROOT/"results"/(key+".json"))["rows"]
        indices=[i for i,r in enumerate(ref) if r["group"]=="recover"]
        if not indices:
            continue
        paths=read(f"paths/{key}.json")["rows"]
        history=torch.tensor(read(ROOT/"events"/(key+".json"))["history"],dtype=torch.float64)
        ids=torch.tensor([ref[i]["pipe"] for i in indices])
        x=history[-1:].expand(len(ids),-1)
        chart,live,_,_=damaged(g,x,ids)
        for seed,model in enumerate(models):
            h=history_state(model,g,history).expand(len(ids),-1,-1).clone()
            for j,q in zip(indices,cross(model,live,chart,x,h,True),strict=True):
                for path,diag in ((paths[j+seed*len(ref)]["write"]["path"],"ww"),
                                  (ref[j]["reset"+str(seed)]["path"],"rr")):
                    step=path[min(2,len(path)-1)]
                    close(q[diag],[step["nom_diss_kw"],step["nom_max_deficit"]])
                table.append(dict(key=key,seed=seed,pipe=ref[j]["pipe"],**q))
    _write_json(Path(f"cross/{s}.json"),table)
    print("verified",s,len(table))


if __name__=="__main__":
    main()

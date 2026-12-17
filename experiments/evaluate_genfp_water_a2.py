"""A2: evaluate only after all four E12 checkpoints have been locked."""

import argparse
import json
from pathlib import Path

import torch

from assess_genfp_water_w1_dual import PANEL_HASHES, learned
from audit_genfp_water_d2 import direct
from diagnose_genfp_gru_switch import D2_HASH, call, gate_stats
from genfp_water_d2 import ADAPTER, ROOT, TOL, damaged, load_graphs
from run_genfp_water_d2 import fields, history_state, neural
from run_neural_physarum_v2 import _write_json
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file, sha256_tensors
from src.physical_observables import prepare_topology
from train_genfp_boundary_heads import load_panels
from train_genfp_water_a2 import ARMS, EPOCHS, LR, PANEL
from train_genfp_water_w1_dual import W1_HASHES, archived_model


SUMMARY_HASH="c2cff85f53a180fabdba0800c5b89eeecf0cdcd32369b4db101b264541ac7f42"
EVAL=Path("eval")


def read(path,digest):
    if sha256_file(path)!=digest:
        raise ValueError(f"Frozen input changed: {path}")
    return json.loads(path.read_text())


def locked_models(seed):
    models={}
    for s in (0,1):
        manifests=[]
        for arm in ARMS:
            root=Path("out")/f"{arm}{s}"
            meta=json.loads((root/"manifest.json").read_text())
            path=root/"e12.pt"
            assert (meta["seed"],meta["arm"],meta["lr"],meta["updates"])==(s,arm,LR,192)
            assert meta["base"]==W1_HASHES["probe"][s] and meta["weights"]==sha256_file(path)
            assert meta["panel"]==sha256_file(PANEL)
            assert len(meta["schedule"])==len(meta["history"])==EPOCHS
            for order in meta["schedule"]:
                assert sorted(i for b in order for i in b["ids"])==list(range(64))
            manifests.append(meta)
            if s==seed:
                m=archived_model(Path("archived_w1"),"probe",s,"cpu",dual=False)
                assert sha256_tensors(m.state_dict())==meta["initial"]
                m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
                models[arm]=m.eval()
        for field in ("initial","panel","schedule","device","base"):
            assert manifests[0][field]==manifests[1][field]
    models["base"]=archived_model(Path("archived_w1"),"probe",seed,"cpu",dual=False)
    return models


def diagnostic(model,g,h,x,chart,live,locked):
    top=prepare_topology(live)
    intact=g.slice(torch.zeros(len(x),dtype=torch.long))
    outputs=[]
    for graph in (intact,live):
        obs=fields(graph,chart,top,x)
        _,_,gate=call(model,model.bind_graph(graph,top),obs,top,chart,x,h)
        outputs.append(gate_stats(model,gate,top.edge_mask & ~locked))
    return [{name:{k:float(v[i]) for k,v in values.items()}
             for name,values in zip(("intact","shock"),outputs,strict=True)} for i in range(len(x))]


def check_terminal(records,chart,emergency,locked,x):
    y=torch.tensor([r["terminal"] for r in records],dtype=x.dtype)
    chart.require_feasible(y)
    assert torch.equal(x[locked],y[locked])
    literal=direct(y,chart,locked,emergency)
    for k in ("nom_diss_kw","nom_obj","nom_max_deficit"):
        saved=torch.tensor([r["path"][-1][k] for r in records],dtype=x.dtype)
        torch.testing.assert_close(saved,literal[k],atol=1e-6,rtol=1e-7)
        if k=="nom_max_deficit":
            assert torch.equal(saved<=TOL,literal[k]<=TOL)


def event_eval(key,g,seed,models,frozen,summary,*,capture_gates=True):
    events=read(ROOT/"events"/f"{key}.json",frozen["hashes"][f"events/{key}.json"])
    old=read(ROOT/"results"/f"{key}.json",summary["result_sha256"][key])
    assert events["graph"]==batch_fingerprint(g) and old["events"]==D2_HASH
    history=torch.tensor(events["history"],dtype=torch.float64)
    ids=torch.tensor([e["pipe"] for e in events["events"]])
    start=history[-1:].expand(len(ids),-1)
    chart,live,emergency,locked=damaged(g,start,ids)
    result=[]
    for e,ref in zip(events["events"],old["rows"],strict=True):
        assert (e["pipe"],e["group"])==(ref["pipe"],ref["group"])
        result.append(dict(pipe=e["pipe"],group=e["group"],gates={}))
    for arm,model in models.items():
        h=history_state(model,g,history).expand(len(ids),-1,-1).clone()
        if capture_gates:
            stats=diagnostic(model,g,h,start,chart,live,locked)
            for row,values in zip(result,stats,strict=True):
                row["gates"][arm]=values
        if arm=="base":
            continue
        for mode in ("keep","reset"):
            records,_=neural(model,g,start,ids,h.clone(),mode)
            check_terminal(records,chart,emergency,locked,start)
            for row,p,e in zip(result,records,events["events"],strict=True):
                for k in ("nom_obj","nom_max_deficit","nom_diss_kw"):
                    assert abs(p["path"][0][k]-e["shock"][k])<1e-7*(1+abs(e["shock"][k]))
                row[arm+"_"+mode]=p
    _write_json(EVAL/f"{key}_{seed}.json",dict(key=key,seed=seed,rows=result,
                reference=summary["result_sha256"][key],weights={a:sha256_tensors(m.state_dict())
                for a,m in models.items()}))


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("shard",type=int)
    p.add_argument("--shards",type=int,default=24)
    args=p.parse_args()
    torch.set_num_threads(1)
    enable_strict_determinism(12)
    if args.shard<0:
        seed=-args.shard-1
        models=locked_models(seed)
        assert sha256_file(Path("fresh.pt"))==PANEL_HASHES["independent"]
        data=load_panels(Path("fresh.pt"),"cpu")[0]
        out={}
        for split in ("id","ood"):
            for head,g in enumerate(data[split]):
                out[f"{split}_{head}"]={a:learned(m,g,0.,torch.device("cpu"),keep_path=False)["rows"]
                                        for a,m in models.items()}
        _write_json(EVAL/f"nominal{seed}.json",out)
    else:
        frozen=read(ROOT/"frozen.json",D2_HASH)
        summary=read(ROOT/"GENFP_WATER_D2_2026-12-12.json",SUMMARY_HASH)
        assert sha256_file(ROOT/"graphs.pt")==frozen["hashes"]["graphs.pt"]
        graphs=load_graphs()
        jobs=[(k,s) for k in graphs for s in (0,1)]
        for key,seed in jobs[args.shard::args.shards]:
            models=locked_models(seed)
            before=[sha256_tensors(m.state_dict()) for m in models.values()]
            event_eval(key,graphs[key],seed,models,frozen,summary)
            assert before==[sha256_tensors(m.state_dict()) for m in models.values()]
            print(key,seed,flush=True)
    print("verified",args.shard,flush=True)


if __name__=="__main__":
    main()

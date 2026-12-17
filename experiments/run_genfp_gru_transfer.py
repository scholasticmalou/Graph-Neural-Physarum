"""Full trajectories with a single first-step carry intervention on frozen GenFP."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import torch

import diagnose_genfp_linear_switch as lin
from audit_genfp_water_d2 import direct
from diagnose_genfp_gru_switch import D2_HASH, gates, replay
from genfp_water_d2 import ROOT, TOL, damaged, load_graphs, tv
from run_genfp_water_d2 import history_state, neural
from run_neural_physarum_v2 import _chart, _write_json
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file, sha256_tensors
from src.neural_physarum_v2 import rollout
from src.physical_observables import prepare_topology
from train_genfp_linear_switch import ARCHIVE_HASH, load_trained
from train_genfp_water_w1_dual import archived_model


def read(path, digest=None):
    path=Path(path)
    if digest and sha256_file(path)!=digest:
        raise ValueError(f"Input changed: {path}")
    return json.loads(path.read_text())


@contextmanager
def first_write(model, initial):
    """Change the GRU output, so the action and the carried state use the same write."""
    record=[]
    def replace_first(cell, args, output):
        u,h=args
        parts=gates(cell,u,h)
        torch.testing.assert_close(parts["carry"]+parts["write"],output,rtol=1e-12,atol=2e-14)
        if not record:
            torch.testing.assert_close(h,initial.flatten(0,1),rtol=0.,atol=0.)
            if not parts["carry"].count_nonzero():
                raise ValueError("No incoming memory to intervene on")
            record.append(len(h))
            return parts["write"]
        record.append(len(h))
        return None
    handle=model.memory.register_forward_hook(replace_first)
    try:
        yield record
    finally:
        handle.remove()
    if not record:
        raise ValueError("No switch step")


def close(a,b):
    torch.testing.assert_close(torch.as_tensor(a,dtype=torch.float64),
                               torch.as_tensor(b,dtype=torch.float64),rtol=1e-8,atol=1e-9)


def water(key,g,models,frozen,summary):
    ev=read(ROOT/"events"/f"{key}.json",frozen["hashes"][f"events/{key}.json"])
    ref=read(ROOT/"results"/f"{key}.json",summary["result_sha256"][key])
    assert ev["graph"]==batch_fingerprint(g) and ref["events"]==D2_HASH
    prior={(r["pipe"],r["seed"]):r for r in read(Path("prior")/f"{key}.json")}
    ids=torch.tensor([e["pipe"] for e in ev["events"]])
    history=torch.tensor(ev["history"],dtype=torch.float64)
    old=history[-1:].expand(len(ids),-1)
    chart,_,emergency,locked=damaged(g,old,ids)
    rows=[]
    for seed,model in enumerate(models):
        incoming=history_state(model,g,history).expand(len(ids),-1,-1).clone()
        with first_write(model,incoming) as calls:
            paths,_=neural(model,g,old,ids,incoming,"keep")
        assert len(calls)==max(len(p["path"])-1 for p in paths)
        terminal=torch.tensor([p["terminal"] for p in paths],dtype=torch.float64)
        chart.require_feasible(terminal)
        assert torch.equal(terminal[locked],old[locked])
        check=direct(terminal,chart,locked,emergency)
        for i,(p,r) in enumerate(zip(paths,ref["rows"],strict=True)):
            assert r["pipe"]==int(ids[i]) and r["group"]==ev["events"][i]["group"]
            first=p["path"][1]
            close([first[k] for k in ("move","nom_obj","nom_max_deficit","nom_diss_kw")],
                  prior[r["pipe"],seed]["raw"]["no_copy"])
            for k in ("nom_obj","nom_max_deficit","nom_diss_kw"):
                close(p["path"][0][k],r["stay"]["path"][0][k])
                close(p["path"][-1][k],float(check[k][i]))
            assert (p["path"][-1]["nom_max_deficit"]<=TOL)==bool(check["nom_max_deficit"][i]<=TOL)
            rows.append({"seed":seed,"pipe":r["pipe"],"group":r["group"],"write":p})
    _write_json(Path("paths")/f"{key}.json",{"key":key,"ref":summary["result_sha256"][key],"rows":rows})


def linear(seed):
    base=lin.load_model(Path("sparse"),seed)
    trained,_=load_trained(Path("sparse"),Path("arms"),seed)
    models={"original":base,"switch":trained["switch"]}
    before={k:sha256_tensors(m.state_dict()) for k,m in models.items()}
    raw=read("linear.json",ARCHIVE_HASH)
    data=read("trained.json","89348e2995896a8bd15a0f310a769fc68b48d0b421c352e09eb7cf4111bcff11")
    previous={r["key"]:r for r in read(f"prior/L_{seed}.json")}
    rows=[]
    for n,s in lin.SPECS:
        batch=lin.generate_delaunay_dataset(8,n,n,regime=lin.TASK["regime"],seed=s,
                    num_scenarios=lin.recommended_fullcover_scenarios(n),dtype=torch.float64)
        for i in range(8):
            a=batch.slice(slice(i,i+1))
            b,_=lin.switch_demands(a)
            for direction,old,new in (("A_to_B",a,b),("B_to_A",b,a)):
                def select(block):
                    return next(r for r in block["rows"] if
                                (r["n"],r["index"],r["direction"],r["seed"])==(n,i,direction,seed))
                old_ref,ref=select(raw),select(data)
                assert ref["old"]==batch_fingerprint(old) and ref["new"]==batch_fingerprint(new)
                chart,top=_chart(old),prepare_topology(old)
                past=rollout(base,chart,old,steps=lin.PREFIX).shares
                x=past[-1]
                cost=lin.check_score(x,new,chart)
                for name,m in models.items():
                    h,_,_=replay(m,old,past,False)
                    obs=lin.fields(m,chart,top,new,x)
                    def run(hidden):
                        return lin.np_continue(m,chart,top,new,past[0],x,hidden,obs,cost)
                    keep=ref["switch"] if name=="switch" else old_ref["keep"]
                    reset=run(None) if name=="switch" else old_ref["reset"]
                    with first_write(m,h) as calls:
                        write=run(h)
                    assert len(calls)==len(write["states"])-1
                    prior=previous[f"L_{n}_{i}_{direction}_{seed}_{name}"]
                    for arm,p in (("keep",keep),("reset",reset),("no_copy",write)):
                        close(p["states"][0],x[0])
                        move=float(tv(x,torch.tensor(p["states"][1],dtype=x.dtype)[None]))
                        close([move,p["cost"][1]],prior["raw"][arm])
                    rows.append(dict(n=n,index=i,direction=direction,seed=seed,model=name,
                                     write=write,keep=keep,reset=reset,unit=ref["unit"]))
    assert before=={k:sha256_tensors(m.state_dict()) for k,m in models.items()}
    _write_json(Path(f"paths/L_{seed}.json"),rows)


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("domain",choices=("linear","water"))
    p.add_argument("index",type=int)
    a=p.parse_args()
    torch.set_num_threads(1)
    enable_strict_determinism(11)
    if a.domain=="linear":
        linear(a.index)
    else:
        frozen=read(ROOT/"frozen.json",D2_HASH)
        summary=read(ROOT/"GENFP_WATER_D2_2026-12-12.json",
                     "c2cff85f53a180fabdba0800c5b89eeecf0cdcd32369b4db101b264541ac7f42")
        assert sha256_file(ROOT/"graphs.pt")==frozen["hashes"]["graphs.pt"]
        models=[archived_model(Path("archived_w1"),"probe",s,"cpu",dual=False) for s in (0,1)]
        before=[sha256_tensors(m.state_dict()) for m in models]
        for key,g in list(load_graphs().items())[a.index::16]:
            water(key,g,models,frozen,summary)
            print(key,flush=True)
        assert before==[sha256_tensors(m.state_dict()) for m in models]
    print("verified",a.domain,a.index,flush=True)


if __name__=="__main__":
    main()

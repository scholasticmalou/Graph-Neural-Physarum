"""Read-only A3 evaluation: same D2 material histories and A1 nominal cities."""
import argparse
import json
from pathlib import Path

import torch

import evaluate_genfp_water_a2 as paired
from run_neural_physarum_v2 import _write_json
from src.determinism import enable_strict_determinism, sha256_file, sha256_tensors


def read(path):
    return Path(path).read_text(encoding="utf-8")


def locked():
    models=[]
    for seed in (0,1):
        root=Path(f"out/cold{seed}")
        ref=Path(f"prior/out/switch{seed}")
        teacher=Path(f"out/replay{seed}")
        orig,hot,cold=[json.loads(read(p/"manifest.json")) for p in (ref,teacher,root)]
        assert orig["weights"]==sha256_file(ref/"e12.pt")==hot["source"]==cold["source"]
        assert hot["starts"]==cold["starts"] and len(cold["starts"])==192
        assert cold["arm"]=="cold" and hot["arm"]=="replay"
        for k in ("seed","initial","lr","schedule","updates","base","panel","device"):
            assert orig[k]==cold[k]==hot[k],k
        assert orig["seed"]==seed and orig["updates"]==192
        assert cold["panel"]==sha256_file(paired.PANEL)
        for a,b,c in zip(orig["history"],hot["history"],cold["history"],strict=True):
            assert a["under"]==b["under"]==c["under"] and a["loss"]==b["loss"]
        assert cold["weights"]==sha256_file(root/"e12.pt")
        state=lambda p:torch.load(p/"e12.pt",weights_only=True,map_location="cpu")
        assert sha256_tensors(state(ref))==sha256_tensors(state(teacher))
        m=paired.archived_model(Path("archived_w1"),"probe",seed,"cpu",dual=False)
        assert sha256_tensors(m.state_dict())==cold["initial"]
        m.load_state_dict(state(root),strict=True)
        models.append(m.eval())
    return models


def city(name,models):
    import evaluate_genfp_water_a1 as real
    graph,adapter,_=real.real(name,"cpu")
    prev=json.loads(read(f"a1/out/{name}.json"))
    assert prev["graph_sha256"]==real.batch_fingerprint(graph)
    assert adapter.lambda_fail==0 and prev["tol_m"]==real.SERVICE_TOL_M==1e-4
    outputs=[]
    for seed,m in enumerate(models):
        ref,=[r for r in prev["runs"] if r["method"]=="probe" and r["seed"]==seed]
        new=real.learned(m,graph,adapter,"cold")
        assert ref["weights"]==paired.W1_HASHES["probe"][seed]
        assert new["path"][0]==ref["path"][0] and new["last_step"]==15
        outputs.append(dict(seed=seed,weights=sha256_tensors(m.state_dict()),**new))
    _write_json(Path(f"eval/{name}.json"),outputs)


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("shard",type=int)
    parser.add_argument("--shards",type=int,default=24)
    args=parser.parse_args()
    torch.set_num_threads(1)
    enable_strict_determinism(12 if args.shard>=-2 else 0)
    models=locked()
    hashes=[sha256_tensors(m.state_dict()) for m in models]
    if args.shard < -2:
        city(("modena","pescara","hanoi")[-args.shard-3],models)
    elif args.shard<0:
        seed=-args.shard-1
        assert sha256_file(Path("fresh.pt"))==paired.PANEL_HASHES["independent"]
        data=paired.load_panels(Path("fresh.pt"),"cpu")[0]
        out={}
        for split in ("id","ood"):
            for head,g in enumerate(data[split]):
                rows=paired.learned(models[seed],g,0.,torch.device("cpu"),keep_path=False)["rows"]
                out[f"{split}_{head}"]=rows
        _write_json(Path(f"eval/nominal{seed}.json"),out)
    else:
        root=paired.ROOT
        frozen=paired.read(root/"frozen.json",paired.D2_HASH)
        summary=paired.read(root/"GENFP_WATER_D2_2026-12-12.json",paired.SUMMARY_HASH)
        assert sha256_file(root/"graphs.pt")==frozen["hashes"]["graphs.pt"]
        graphs=paired.load_graphs()
        jobs=[(k,s) for k in graphs for s in (0,1)]
        for key,seed in jobs[args.shard::args.shards]:
            paired.event_eval(key,graphs[key],seed,{"cold":models[seed]},frozen,summary)
    assert hashes==[sha256_tensors(m.state_dict()) for m in models]
    print("verified",args.shard,flush=True)


if __name__=="__main__":
    main()

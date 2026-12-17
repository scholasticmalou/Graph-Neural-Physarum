"""Closed-loop shared student on identical physical tasks; no teacher inputs."""
import json
import sys
from pathlib import Path

import torch
from evaluate_pressure_alignment import e
from summarize_competition import cluster,metric,verify_row
from train_shared_replay import ROOT


@torch.no_grad()
def run(shard):
    torch.set_num_threads(1)
    e.a.enable_strict_determinism(0)
    ref=e.read(Path(f"eval/{shard}.json"))
    cases=e.inputs(ref["split"],ref["head"],ref["j"],True,
                   folder=Path("confirm" if ref["confirm"] else "independent"))
    outputs={key:{} for key in cases}
    for seed in (0,1):
        root=ROOT/f"out/shared{seed}"
        meta=e.read(root/"manifest.json")
        assert meta["seed"]==seed and e.digest(root/"e12.pt")==meta["sha"]
        m=e.train.build("path",seed)
        assert e.a.sha256_tensors(m.state_dict())==meta["initial"]
        m.load_state_dict(torch.load(root/"e12.pt",weights_only=True),strict=True)
        m.eval()
        before=e.a.sha256_tensors(m.state_dict())
        for key,batch in cases.items():
            rows=e.evaluate(m,"path",batch,None)
            for r,z in zip(rows,ref["outputs"][key][f"path{seed}"],strict=True):
                assert r["start"]==z["start"]
                verify_row(r)
            outputs[key][str(seed)]=rows
        assert before==e.a.sha256_tensors(m.state_dict())
    (ROOT/f"test/{shard}.json").write_text(json.dumps(outputs,allow_nan=False))
    print("verified",shard)


def summary():
    groups={}
    hashes={}
    for shard in range(40):
        ref=e.read(Path(f"eval/{shard}.json"))
        path=ROOT/f"test/{shard}.json"
        hashes[shard]=e.digest(path)
        dataset=e.read(path)
        prefix="confirm" if ref["confirm"] else "prior"
        dim=ref["split"].split("_")[-1]
        for task,cells in dataset.items():
            for s,values in cells.items():
                for j,r in enumerate(values):
                    originals={k:ref["outputs"][task][k+s][j] for k in ("path","w1","replay","margin")}
                    for group in ("all",f"seed{s}",f"{dim}_{ref['head']}",f"{dim}_{ref['head']}_{s}"):
                        groups.setdefault(f"{prefix}/{task}/{group}",[]).append((f"{dim}_{ref['j']+j}",r,originals))
    results={}
    for name,rows in groups.items():
        out=metric([r for _,r,_ in rows])
        if name.endswith("/all"):
            assert len(rows)==160
        for a in ("w1","path","margin"):
            pairs=[(k,r,x[a]) for k,r,x in rows]
            keys=("ok","area","relost","new","clean","diss","obj") if name.endswith("/all") else ("obj",)
            out[a]={f:cluster(pairs,f,log=f in ("obj","diss")) for f in keys}
        subset=[r for k,r,x in rows if x["path"]["relost"]]
        out["p_relost"]=dict(n=len(subset),ok=sum(r["ok"] for r in subset),relost=sum(r["relost"] for r in subset))
        results[name]=out
    output=Path("GENFP_SHARED_REPLAY_2026-12-12.json")
    output.write_text(json.dumps(dict(groups=results,hashes=hashes),indent=2,allow_nan=False))
    print(e.digest(output))


if __name__=="__main__":
    summary() if sys.argv[1]=="summary" else run(int(sys.argv[1]))

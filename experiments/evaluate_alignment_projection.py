"""Compare direct nominal continuation to a projected displacement, with M and P references."""
from pathlib import Path
import json
import sys

import torch

import evaluate_competition as e
from summarize_competition import metric,cluster,verify_row
from train_alignment_projection import ROOT,teacher


@torch.no_grad()
def evaluate(shard):
    torch.set_num_threads(1)
    e.a.enable_strict_determinism(0)
    old=e.read(Path(f"eval/{shard}.json"))
    cases=e.inputs(old["split"],old["head"],old["j"],True,
                   folder=Path("confirm" if old["confirm"] else "independent"))
    outputs={name:{} for name in cases}
    for seed in (0,1):
        for arm in ("raw","project"):
            key=arm+str(seed)
            m=teacher(seed,"tight")
            root=ROOT/f"out/{key}"
            meta=e.read(root/"manifest.json")
            assert meta["seed"]==seed and meta["arm"]==arm
            assert meta["initial"]==e.a.sha256_tensors(m.state_dict())==old["hashes"][f"margin{seed}"]
            assert meta["source"]==e.digest(Path(f"out/margin{seed}/e12.pt"))
            assert meta["schedule"]==e.digest(Path(f"out/margin{seed}/history.json"))
            assert meta["sha"]==e.digest(root/"e12.pt")
            m.load_state_dict(torch.load(root/"e12.pt",weights_only=True))
            before=e.a.sha256_tensors(m.state_dict())
            for task,batch in cases.items():
                values=e.evaluate(m,"path",batch,None)
                for v,ref in zip(values,old["outputs"][task][f"path{seed}"],strict=True):
                    verify_row(v)
                    assert v["start"]==ref["start"]
                outputs[task][key]=values
            assert before==e.a.sha256_tensors(m.state_dict())
    (ROOT/f"eval/{shard}.json").write_text(json.dumps(outputs,allow_nan=False))
    print("verified",shard)


def summary():
    groups={}
    hashes={}
    for shard in range(40):
        path=ROOT/f"eval/{shard}.json"
        ref=e.read(Path(f"eval/{shard}.json"))
        data=e.read(path)
        hashes[shard]=e.digest(path)
        prefix="confirm" if ref["confirm"] else "prior"
        size=ref["split"].split("_")[-1]
        h=ref["head"]
        for task,methods in data.items():
            for s in ("0","1"):
                for i in range(8):
                    key=f"{size}_{ref['j']+i}"
                    record={a:methods[a+s][i] for a in ("raw","project")}
                    record.update({a:ref["outputs"][task][a+s][i] for a in ("path","margin","w1","replay")})
                    for group in ("all",f"seed{s}",f"{size}_{h}",f"{size}_{h}_{s}"):
                        groups.setdefault(f"{prefix}/{task}/{group}",[]).append((key,record))
    out={}
    for label,rows in groups.items():
        full=label.endswith("/all")
        if full:
            assert len(rows)==160
        result={}
        for arm in ("raw","project"):
            v=metric([r[arm] for k,r in rows])
            prev=[r[arm] for k,r in rows if r["path"]["relost"]]
            v["p_relost"]=dict(n=len(prev),ok=sum(x["ok"] for x in prev),relost=sum(x["relost"] for x in prev))
            for base in (("path","margin","w1","raw") if full else ("w1",)):
                if base==arm:
                    continue
                pairs=[(k,r[arm],r[base]) for k,r in rows]
                fields=("obj","diss","area","relost","ok","clean","new") if full else ("obj",)
                v["vs_"+base]={f:cluster(pairs,f,log=f in ("diss","obj")) for f in fields}
            result[arm]=v
        out[label]=result
    audit={}
    for arm in ("raw","project"):
        for s in (0,1):
            records=e.read(ROOT/f"out/{arm}{s}/history.json")
            steps=[x for r in records for x in r["updates"]]
            assert len(steps)==192
            audit[f"{arm}{s}"]=dict(n=len(steps),constrained=sum(v["face"]>0 for v in steps),
                rejected=sum(v["face"]==4 for v in steps),challenge_up=sum(v["actual_c"]>1e-9 for v in steps),
                nominal_up=sum(v["actual_n"]>1e-9 for v in steps))
    path=Path("GENFP_ALIGNMENT_PROJECTION_2026-12-12.json")
    path.write_text(json.dumps(dict(groups=out,training=audit,hashes=hashes),indent=2,allow_nan=False))
    print(e.digest(path),audit)


if __name__=="__main__":
    summary() if sys.argv[1]=="summary" else evaluate(int(sys.argv[1]))

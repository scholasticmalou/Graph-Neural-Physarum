"""Fixed E12 D2 replay and nominal protection. No real holdouts."""
from pathlib import Path
import json
import sys

import torch
import evaluate_genfp_water_a2 as a
from train_genfp_water_reflex import model_for


@torch.no_grad()
def run(shard):
    torch.set_num_threads(1)
    a.enable_strict_determinism(12)
    models=[]
    for s in (0,1):
        root=Path(f"out/reflex{s}")
        meta=json.loads((root/"manifest.json").read_text())
        old=json.loads(Path(f"prior/out/switch{s}/manifest.json").read_text())
        for k in ("schedule","base","panel","seed","initial","updates","device","lr"):
            assert old[k]==meta[k]
        assert meta["weights"]==a.sha256_file(root/"e12.pt")
        m=model_for(s)
        m.load_state_dict(torch.load(root/"e12.pt",weights_only=True))
        models.append(m.eval())
    before=[a.sha256_tensors(m.state_dict()) for m in models]
    if shard<0:
        seed=-shard-1
        assert a.sha256_file(Path("fresh.pt"))==a.PANEL_HASHES["independent"]
        data=a.load_panels(Path("fresh.pt"),"cpu")[0]
        out={}
        for split in ("id","ood"):
            for h,g in enumerate(data[split]):
                out[f"{split}_{h}"]=a.learned(models[seed],g,0.,torch.device("cpu"),keep_path=False)["rows"]
        a._write_json(Path(f"eval/nominal{seed}.json"),out)
    else:
        frozen=a.read(a.ROOT/"frozen.json",a.D2_HASH)
        summary=a.read(a.ROOT/"GENFP_WATER_D2_2026-12-12.json",a.SUMMARY_HASH)
        assert a.sha256_file(a.ROOT/"graphs.pt")==frozen["hashes"]["graphs.pt"]
        graphs=a.load_graphs()
        jobs=[(k,s) for k in graphs for s in (0,1)]
        for key,seed in jobs[shard::24]:
            a.event_eval(key,graphs[key],seed,{"reflex":models[seed]},frozen,summary,capture_gates=False)
    assert before==[a.sha256_tensors(m.state_dict()) for m in models]
    print("verified",shard)


if __name__=="__main__":
    run(int(sys.argv[1]))

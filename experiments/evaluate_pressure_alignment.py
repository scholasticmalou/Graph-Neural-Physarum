"""Same original nominal scoring for P and all factorial cells on both panels."""
from pathlib import Path
import json
import sys

import torch

import evaluate_competition as e
from train_pressure_alignment import ARMS


METHODS=("w1","path","replay",*ARMS)


def locked():
    models={}
    for s in (0,1):
        source=Path(f"prior/out/path{s}/manifest.json")
        p=e.read(source)
        for arm in METHODS:
            model=e.train.build("path",s)
            assert e.a.sha256_tensors(model.state_dict())==p["initial"]
            if arm!="w1":
                root=Path("prior" if arm in ("path","replay") else ".")/f"out/{arm}{s}"
                meta=e.read(root/"manifest.json")
                assert meta["arm"]==arm and meta["seed"]==s and meta["initial"]==p["initial"]
                assert len(meta["history"])==12 and meta["sha"]==e.digest(root/"e12.pt")
                if arm in ARMS:
                    assert meta["source"]==e.digest(source)
                    for x,y in zip(p["history"],meta["history"],strict=True):
                        assert all(x[k]==y[k] for k in ("epoch","task","replay","order"))
                        assert len(y["stats"])==x["updates"]==16
                model.load_state_dict(torch.load(root/"e12.pt",weights_only=True))
            models[arm+str(s)]=model.eval()
    return models


@torch.no_grad()
def run(shard):
    torch.set_num_threads(1)
    e.a.enable_strict_determinism(0)
    models=locked()
    hashes=e.fingerprint(models)
    new=shard>=20
    split,h,j=e.JOBS[shard%20]
    cases=e.inputs(split,h,j,True,folder=Path("confirm" if new else "independent"))
    if not new:
        ref=e.read(Path(f"prior/eval/{shard}.json"))
        assert ref["split"]==split and ref["head"]==h and ref["j"]==j
    data={}
    for name,batch in cases.items():
        cells={}
        for key,m in models.items():
            rows=e.evaluate(m,"path",batch,None)
            if not new and key[:-1] in ("w1","path","replay"):
                assert hashes[key]==ref["weights"][key]
                for x,y in zip(rows,ref["outputs"][name][key],strict=True):
                    assert all(x[f]==y[f] for f in ("first","ok","new","clean","relost","target"))
                    for field in ("path","final","moves"):
                        torch.testing.assert_close(torch.tensor(x[field],dtype=torch.double),
                            torch.tensor(y[field],dtype=torch.double),atol=1e-10,rtol=1e-9)
            cells[key]=rows
        data[name]=cells
    assert hashes==e.fingerprint(models)
    packet=dict(shard=shard,split=split,head=h,j=j,confirm=new,hashes=hashes,outputs=data)
    Path(f"eval/{shard}.json").write_text(json.dumps(packet,allow_nan=False))
    print("verified",shard)


if __name__=="__main__":
    run(int(sys.argv[1]))

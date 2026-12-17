"""Frozen synthetic water comparison, aligned to U3. No city data imports."""
import sys
import os
import json
import csv
import time
from pathlib import Path

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
U3=Path(os.environ["GENFP_U3"])
sys.path.insert(0,str(U3))
import src
src.__path__.append(str(HERE))
from common_domains import Water, digest, hw
from src.genfp_water_load_observation import WaterLoadMean
from src.neural_physarum_v2 import rollout

LOCK=["f595e978a447fa9c2121f1f7628435798252382036c0ab3b093f59fb3d907357",
      "8edb25354aa517ee93012c6e2445c101b6cb2984ee75389e78de7bf1e4d602d1"]


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    assert digest(U3/"output/sealed.json")=="65c1e24027b76f5372f9db52315fb49f339ed0d976f139d325eb19286a0b56a7"
    cols,stats={},{}
    for seed in (0,1):
        w=HERE/f"probe{seed}/e24.pt"
        assert digest(w)==LOCK[seed]
        model=WaterLoadMean(enabled=True).double().eval()
        model.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
        for idx,(n,head) in enumerate(((22,100),(22,85),(42,100),(42,85)),12):
            ds=Water(n,head)
            tag=f"water{idx:03d}"
            meta=json.loads((U3/f"output/{tag}.json").read_text())
            assert ds.keys==meta["keys"] and ds.label==meta["label"]
            k=f"{tag}/{seed}"
            tic=time.perf_counter()
            with hw.track_gga_calls() as cost:
                policy=model.bind_graph(ds.g,ds.top,0.)
                trajectory=rollout(policy,ds.co,ds.g,topology=ds.top,steps=15,initial=ds.x)
                hw.solve_hazen_williams(ds.co.to_native(trajectory.shares[-1]),ds.g)
            t=time.perf_counter()-tic
            assert cost.total_batch_scenarios==16*(16+15*(head==85))
            with hw.track_gga_calls() as diagnostic:
                for x in trajectory.shares:
                    ds.co.require_feasible(x)
                solves=[hw.solve_hazen_williams(ds.co.to_native(x),ds.g) for x in trajectory.shares]
            out={z:torch.stack([s[z][:,0] for s in solves]).numpy() for z in ("Q","H","diss_kw","min_head")}
            out.update(x=torch.stack(trajectory.shares).numpy())
            with np.load(U3/f"output/{tag}.npz") as prior:
                for a,b in (("Q","q"),("H","p"),("x","x"),("diss_kw","j")):
                    np.testing.assert_array_equal(out[a][0],prior[f"local{seed}/{b}"][0])
            cols.update({k+"/"+a:v for a,v in out.items()})
            stats[k]=dict(seconds=t,ledger=cost.to_dict(),offline=diagnostic.to_dict())
            print(k,head,int((out["min_head"][-1]>=30-1e-4).sum()),float(out["diss_kw"][-1].mean()),flush=True)
    np.savez_compressed(HERE/"w1.npz",**cols)
    hashes={p.name:digest(p) for p in HERE.glob("*.py")}
    (HERE/"proof.json").write_text(json.dumps(dict(inputs=LOCK,ledger=stats,code=hashes,raw=digest(HERE/"w1.npz")),indent=2))
    print("PASS",digest(HERE/"proof.json"))


if __name__=="__main__":
    run()

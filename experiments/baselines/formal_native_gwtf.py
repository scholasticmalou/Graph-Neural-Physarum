"""One reconstructed, author-native Hanoi scenario, isolated from GenFP data and model selection."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import time

import numpy as np
import torch
import wntr


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parent
    src = root / "gwtf_author"
    os.chdir(src)
    sys.path.insert(0, str(src))
    from dataset_generator import run
    torch.set_num_threads(1)
    torch.manual_seed(2000)
    args = json.loads(Path("args_dg.json").read_text())
    config = dict(wdn="hanoi", start_scenario=2000, end_scenario=2000, in_seed=2000,
                  start_time=args["start_time"], end_time=args["end_time"],
                  scenario_type="real", pattern_gen=True, dem_multiplier=1.5,
                  pattern_multiplier=.5, sigma_dem=args["sigma_dem"],sigma_dia=args["sigma_dia"])
    date = Path("networks/hanoi/real/s2000")
    weight = Path("trained_models_2024/hanoi/model_hanoi.pt")
    assert torch.serialization.get_unsafe_globals_in_checkpoint(weight)==[]
    if not (date/"Results-Clean/Measurements_All.xlsx").is_file():
        run(**config,qunc=np.arange(0,.25,.05)*.5)
    network = date/"hanoi.inp"
    assert network.is_file() and (date/"Results-Clean/Measurements_All_Demands.csv").is_file()
    Path("data").mkdir(exist_ok=True)
    load = torch.load
    def safe_load(f, *a, **kw):
        assert Path(f).resolve()==weight.resolve()
        return load(f, map_location="cpu", weights_only=True)
    torch.load = safe_load
    t0 = time.perf_counter()
    try:
        obj = runpy.run_path("planning_dia.py",run_name="__main__")
    finally:
        torch.load = load
    seconds = time.perf_counter()-t0
    original = obj["wds_eval"].edge_attr[0][:obj["n_edges"]//2,1].detach().cpu().numpy()
    proposed = obj["diameter"].reshape(-1).numpy()
    diff = proposed-original
    assert len(original)==34 and np.min(diff)>=0 and np.max(diff)>0
    def simulate(ds):
        w = wntr.network.WaterNetworkModel(str(network))
        assert np.allclose([w.get_link(k).diameter for k in w.pipe_name_list],original,rtol=1e-5,atol=1e-6)
        for k,v in zip(w.pipe_name_list,ds,strict=True):
            w.get_link(k).diameter = float(v)
        w.options.time.duration = int(47*w.options.time.hydraulic_timestep)
        w.options.hydraulic.demand_model="DD"
        res=wntr.sim.WNTRSimulator(w).run_sim()
        field=res.node["pressure"].loc[:,w.junction_name_list].to_numpy()
        assert len(field)==48 and np.isfinite(field).all()
        return dict(min_m=float(field.min()), below40=int((field<40.).sum()),n=int(field.size))
    files = [network,weight,Path("networks/hanoi/real/hanoi.inp"),Path("planning_dia.py"),
             Path("dataset_generator.py"),Path("args.json"),Path("args_dg.json"),
             date/"Results-Clean/Measurements_All_Demands.csv",date/"Results-Clean/Measurements_All.xlsx"]
    report=dict(config=config,qunc=(np.arange(0,.25,.05)*.5).tolist(), sha256={str(f):sha(f) for f in files},
                device="cpu",wntr=wntr.__version__, torch=torch.__version__, epochs=obj["args"].n_epochs,
                seconds=seconds, selected=obj["eval_samples"].tolist(),length=len(diff),expanded=int((diff>0).sum()),
                AC_m=float(np.abs(diff).sum()), MAC_m=float(np.abs(diff).mean()),before_m=original.tolist(),
                after_m=proposed.tolist(), initial=simulate(original), final=simulate(proposed))
    (root/"gwtf.json").write_text(json.dumps(report,indent=2))
    print(report['initial'],report['final'],report['AC_m'],report['MAC_m'])


if __name__=="__main__":
    main()

"""Load a paired CDU checkpoint and evaluate all seven power vectors. No training."""
import argparse
import ast
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from experiments.coordination.wireless_external import UP, PINS, panel, score, sha
from experiments.coordination.wireless_admm import NOISE, PM, REV
from experiments.coordination.wireless_cdu_preflight import (
    item, PrimalModel, DualModel, Trainer, DataLoader, WirelessDataset, wandb,
)

OUT=Path("archive/genfp_cdu_interface_20261217")
FILES=("args.json","primal_model.pt","dual_model.pt")


def trial_bundle(path):
    """Temporary, randomly initialized loader fixture. Usable only on training inputs."""
    tree=ast.parse((UP/"main.py").read_text())
    tree.body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=="make_parser"]
    scope=dict(argparse=argparse,np=np)
    exec(compile(tree,"main.py","exec"),scope)
    with patch.object(sys,"argv",["main.py","--device","cpu","--lr_main","0.0001"]):
        cfg=scope["make_parser"]()
    cfg.noise_var,cfg.P_max,cfg.use_wandb=NOISE,PM,False
    (path/"args.json").write_text(json.dumps(vars(cfg)))
    for name,model in zip(FILES[1:],make_models(cfg),strict=True):
        torch.save(dict(model_state_dict=model.state_dict()),path/name)


def make_models(cfg):
    return PrimalModel(cfg,"cpu",unrolled=cfg.unrolled_primal),DualModel(cfg,"cpu")


def load_bundle(path):
    cfg=argparse.Namespace(**json.loads((path/"args.json").read_text()))
    cfg.use_wandb=False
    cfg.device="cpu"
    for key,value in dict(m=100,n=100,R=2000,T=1,r_min=1.5,ss_param=1.,P_max=PM,
                          constrained_subnetwork=.5,dual_num_blocks=6,noise_var=NOISE).items():
        if not np.isclose(getattr(cfg,key),value,rtol=1e-8,atol=0):
            raise ValueError(f"Incompatible checkpoint: {key}")
    if cfg.graph_type!="regular" or cfg.metric!="rates":
        raise ValueError("The benchmark requires regular graphs and the rates objective.")
    primal,dual=make_models(cfg)
    for name,model in zip(FILES[1:],(primal,dual),strict=True):
        obj=torch.load(path/name,map_location="cpu",weights_only=True)
        model.load_state_dict(obj["model_state_dict"],strict=True)
        model.eval()
    return Trainer(primal,dual,device="cpu",args=cfg,dual_trained=True)


@torch.no_grad()
def replay(trainer,h,seed):
    start=perf_counter()
    graphs=[item(x,trainer.args) for x in h]
    loader=DataLoader(WirelessDataset(graphs),batch_size=len(h),shuffle=False)
    data,_=next(iter(loader))
    loaded=perf_counter()
    torch.manual_seed(seed)
    steps=trainer.unroll_DA(data=data)
    end=perf_counter()
    assert len(steps)==7
    p,rates=[torch.stack([s[j].reshape(len(h),100) for s in steps],1).double().numpy()
             for j in (1,2)]
    p/=PM
    assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1+5e-8
    np.minimum(p,1.,out=p)
    scored=score(h,p)
    # Check all links, not just a mean that could hide a transposition.
    diag=np.diagonal(h,axis1=1,axis2=2)
    coupling=h.copy()
    idx=np.arange(100)
    coupling[:,idx,idx]=0.
    reference=np.log2(1+diag[:,None]*p/(1+p@coupling.transpose(0,2,1)))
    diff=float(np.max(np.abs(reference-rates)))
    assert diff<1.e-4,diff
    return p,scored,dict(max_rate_error=diff,prepare_s=loaded-start,forward_s=end-loaded)


def run(path,split,seed,trial):
    trainer=load_bundle(path)
    h,ok=panel(split)
    if trial:
        assert split=="train"
        h=h[:4]
    powers,metrics,costs=[],[],[]
    for k in range(0,len(h),32):
        u,v,cost=replay(trainer,h[k:k+32],seed+k)
        powers.append(u)
        metrics.append(v)
        costs.append(cost)
    rec=dict(trial=trial,split=split,seed=seed,n=len(h),steps=7,source=REV,channels=PINS[split],
             sources={p.relative_to(UP).as_posix():sha(p) for p in UP.rglob("*.py")},
             script=sha(__file__),torch=torch.__version__,costs=costs,
             adapter=sha(Path(__file__).with_name("wireless_cdu_preflight.py")))
    OUT.mkdir(parents=True,exist_ok=True)
    if trial:
        z,_,_=replay(load_bundle(path),h,seed)
        np.testing.assert_array_equal(z,powers[0])
        rec["reload_match"]=True
        label="gate"
    else:
        rec["bundle"]={f:sha(path/f) for f in FILES}
        label=f"{split}_{seed}_{rec['bundle']['dual_model.pt'][:12]}"
        save=OUT/(label+".npz")
        np.savez_compressed(save,power=np.concatenate(powers),readouts=np.concatenate(metrics),possible=ok)
        rec["arrays"]=sha(save)
    (OUT/(label+".json")).write_text(json.dumps(rec,indent=2,allow_nan=False))
    print(label,len(h),max(c["max_rate_error"] for c in costs),"max absolute rate error")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--bundle",type=Path)
    parser.add_argument("--split",choices=("train","valid","fresh"),default="train")
    parser.add_argument("--seed",type=int,default=0)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    wandb.log=lambda *a,**k:None
    if args.bundle is None:
        if args.split!="train":
            parser.error("Untrained test fixtures are restricted to training inputs.")
        with TemporaryDirectory() as tmp:
            trial_bundle(Path(tmp))
            run(Path(tmp),args.split,args.seed,trial=True)
    else:
        run(args.bundle,args.split,args.seed,trial=False)

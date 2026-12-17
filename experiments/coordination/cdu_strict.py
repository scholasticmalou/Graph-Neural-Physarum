"""Offline CDU 01_train.sh run. Preserve upstream training calls, augment with restart state."""
import argparse
import ast
from collections import defaultdict
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from experiments.coordination import wireless_cdu_preflight as p
from experiments.coordination.wireless_external import sha, UP
from cdu_author_data import ROOT, OUT, SEED, SPLITS
from core.channel import max_D_TxRx

PROTOCOL=ROOT/"experiments/protocols/GENFP_CDU_STRICT_2026-12-17.md"
AUTHOR=UP.resolve()
CHECK=OUT/"checkpoint.pt"
DEVICE="cuda:0"


def info(path):
    return json.loads(path.read_bytes())


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic(path,obj):
    tmp=path.with_suffix(".partial")
    if path.suffix==".pt":
        torch.save(obj,tmp)
    else:
        tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(path)


def status(**fields):
    fields.update(utc=now(),gpu=os.environ["CUDA_VISIBLE_DEVICES"],pid=os.getpid())
    atomic(OUT/"status.json",fields)
    print(fields,flush=True)


def checked_inputs():
    gate=info(ROOT/"archive/genfp_cdu_interface_20261217/gate.json")
    assert gate["reload_match"] and gate["adapter"]==sha(p.__file__)
    for name,h in gate["sources"].items():
        assert sha(AUTHOR/name)==h,name
    data=info(OUT/"data_lock.json")
    assert data["script"]==sha(Path(__file__).with_name("cdu_author_data.py"))
    assert data["seed"]==SEED and data["splits"]==SPLITS
    assert sha(OUT/"data.json")==data["sha"]
    return dict(upstream=gate["source"],sources=gate["sources"],data=data["sha"],
                protocol=sha(PROTOCOL),driver=sha(__file__),torch=torch.__version__,adapter=gate["adapter"])


def generated(m,n,t,r,path,sizes,pm,nv,style,threshold,ratio):
    assert (m,n,t,r,sizes,style,threshold,ratio)==(100,100,1,2000,SPLITS,"regular",.06,20)
    assert np.isclose(pm,p.PM,rtol=1e-12,atol=0) and np.isclose(nv,p.NOISE,rtol=1e-12,atol=0)
    return torch.load(OUT/"data.json",map_location="cpu",weights_only=False)


def snapshot(trainer,multipliers,best,next_cycle):
    return dict(stamp=STAMP,next_cycle=next_cycle,best=best,
                primal=trainer.primal_model.state_dict(),dual=trainer.dual_model.state_dict(),
                popt=trainer.primal_optimizer.state_dict(),dopt=trainer.dual_optimizer.state_dict(),
                multipliers=multipliers,dual_trained=trainer.dual_trained,
                py=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state())


def restore(trainer,d):
    assert d["stamp"]==STAMP
    trainer.primal_model.load_state_dict(d["primal"])
    trainer.dual_model.load_state_dict(d["dual"])
    trainer.primal_optimizer.load_state_dict(d["popt"])
    trainer.dual_optimizer.load_state_dict(d["dopt"])
    trainer.dual_trained=d["dual_trained"]
    random.setstate(d["py"])
    np.random.set_state(d["numpy"])
    torch.set_rng_state(d["cpu"].cpu())
    torch.cuda.set_rng_state(d["cuda"].cpu())
    return d["next_cycle"],d["best"],d["multipliers"]


def begin(trainer,multipliers,best):
    if CHECK.exists():
        return restore(trainer,torch.load(CHECK,weights_only=False))
    return 0,best,multipliers


def finish(trainer,multipliers,best,cycle,loss,path):
    assert np.isfinite(loss)
    assert all(torch.isfinite(z).all() and (z>=0).all() for z in multipliers.values())
    for net in (trainer.primal_model,trainer.dual_model):
        assert torch.isfinite(torch.cat([z.detach().flatten() for z in net.parameters()])).all()
    row=dict(cycle=cycle,completed=cycle+1,dual_updates=(cycle+1)*8,primal_updates=256*(cycle//25),
             val=float(loss),best=float(best),peak=torch.cuda.max_memory_allocated(),
             multipliers={k:v.detach().flatten().tolist() for k,v in multipliers.items()},
             result=str(Path("results")/path))
    if cycle==1999:
        for name,net in (("primal",trainer.primal_model),("dual",trainer.dual_model)):
            state=torch.load(Path(row["result"])/(name+"_model.pt"),weights_only=False)["model_state_dict"]
            assert all(torch.equal(x,state[k]) for k,x in net.state_dict().items())
    atomic(OUT/"history"/f"{cycle:04d}.json",dict(row,utc=now()))
    atomic(CHECK,snapshot(trainer,multipliers,best,cycle+1))
    status(stage="training" if cycle<1999 else "trained",**row)


def author():
    src=AUTHOR/"main.py"
    tree=ast.parse(src.read_bytes())
    tree.body=[node for node in tree.body if isinstance(node,ast.FunctionDef)
               and node.name in ("main","make_parser")]
    main,=[node for node in tree.body if node.name=="main"]
    cycle,=[node for node in ast.walk(main) if isinstance(node,ast.For)
            and isinstance(node.target,ast.Name) and node.target.id=="cycle"]
    branch,=[node for node in ast.walk(main) if isinstance(node,ast.If) and cycle in node.body]
    assert ast.unparse(cycle.iter)=="tqdm(range(args.num_cycles))"
    branch.body.insert(branch.body.index(cycle),ast.parse(
        "resume_at,best_loss,training_multipliers=begin(trainer,training_multipliers,best_loss)").body[0])
    cycle.iter=ast.parse("range(resume_at,args.num_cycles)",mode="eval").body
    cycle.body.append(ast.parse("finish(trainer,training_multipliers,best_loss,cycle,eval_loss,experiment_name)").body[0])
    ns=dict(globals(),PrimalModel=p.PrimalModel,DualModel=p.DualModel,DataLoader=p.DataLoader,
            WirelessDataset=p.WirelessDataset,Trainer=p.Trainer,wandb=p.wandb,create_data=generated,
            uuid=SimpleNamespace(uuid4=lambda:"official"),tqdm=lambda x:x)
    exec(compile(tree,str(src),"exec"),ns)
    with patch.object(sys,"argv",["main.py","--device",DEVICE,"--lr_main","1e-4",
                                  "--lr_primal_multiplier","1e-3","--lr_dual_multiplier","1e-3"]):
        args=ns["make_parser"]()
    args.use_wandb=False
    assert (args.num_cycles,args.num_epochs_dual,args.num_samplers,args.batch_size,
            args.num_iters,args.lambda_sampler,args.training_modes)==(2000,25,128,256,50,"hybrid",["primal","dual"])
    assert args.noisy_training and args.lr_primal_multiplier==args.lr_dual_multiplier==.001
    return args,ns["main"]


def seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def gate(args):
    args.noise_var,args.P_max=p.NOISE,p.PM
    pair=[p.PrimalModel(args,DEVICE,unrolled=args.unrolled_primal),p.DualModel(args,DEVICE)]
    optim={k:torch.optim.Adam(net.parameters(),lr=rate) for k,net,rate in
           zip(("primal","dual"),pair,(args.lr_main,args.lr_dual_main),strict=True)}
    trainer=p.Trainer(*pair,optim,DEVICE,args)
    data=torch.load(OUT/"data.json",map_location="cpu",weights_only=False)
    mult={k:torch.zeros(n,1,device=DEVICE) for k,n in (("primal",4),("dual",6))}
    result={}
    for mode,net,bs in (("dual",pair[1],256),("primal",pair[0],1)):
        before=[u.detach().clone() for u in net.parameters()]
        loader=p.DataLoader(p.WirelessDataset(data["train"][:bs]),batch_size=bs,shuffle=False)
        loss,mult[mode]=trainer.train(0,loader,mult[mode],mode=mode)
        assert np.isfinite(loss) and torch.isfinite(mult[mode]).all()
        assert any(not torch.equal(u,v) for u,v in zip(before,net.parameters()))
        result[mode]=dict(loss=float(loss),multipliers=mult[mode].flatten().tolist())
    assert any(float(u.max())>0 for u in mult.values())
    snap=OUT/"gate_state.pt"
    atomic(snap,snapshot(trainer,mult,1.,1))
    draws=torch.rand(9,device=DEVICE)
    restored=restore(trainer,torch.load(snap,weights_only=False))
    assert torch.equal(draws,torch.rand(9,device=DEVICE))
    assert all(torch.equal(v,restored[2][k]) for k,v in mult.items())
    snap.unlink()
    atomic(OUT/"gate.json",dict(stamp=STAMP,checks=result,rng=True,peak=torch.cuda.max_memory_allocated()))
    print("gate passed",result,flush=True)


def launch():
    global STAMP
    assert __debug__ and torch.cuda.device_count()==1
    torch.set_num_threads(1)
    assert torch.cuda.mem_get_info()[0]>.94*torch.cuda.mem_get_info()[1],"GPU occupied"
    p.wandb.log=lambda *args,**kwargs:None
    STAMP=checked_inputs()
    args,main=author()
    os.chdir(OUT)
    if not (OUT/"gate.json").exists():
        status(stage="gate")
        seed()
        gate(args)
        torch.cuda.empty_cache()
        args,main=author()
    assert info(OUT/"gate.json")["stamp"]==STAMP
    (OUT/"history").mkdir(exist_ok=True)
    status(stage="start")
    seed()
    main(args)


if __name__=="__main__":
    with (OUT/"lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (OUT/"driver.log").open("a",buffering=1) as stream:
            sys.stdout=sys.stderr=stream
            try:
                launch()
            except BaseException as e:
                import traceback
                traceback.print_exc()
                status(stage="failed",error=repr(e))
                raise

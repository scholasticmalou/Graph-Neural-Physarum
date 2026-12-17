"""Other protocol-defined linear tasks. No real transfer and no reuse of Suite A labels."""
import argparse
from pathlib import Path
import json
import hashlib
import time
import numpy as np
import torch
import run_genfp as gen
import run_neural_physarum_v2 as npv
from audit_genfp_linear import SPLIT_NAMES
from formal_linear import (model_for, score, train, predict, _write_json, enable_strict_determinism,
                           batch_fingerprint, sha256_file, sparsify, read)

REF = Path("phase2_3_unified_results.json")
ARCHIVE = "0e1b72f1606db82435d6cbc203b94eddad5e7fdebc7e8e743cdc48a3499e6750"
TASKS = ("suite_b_fullcover","suite_gamma1_5","suite_h1")


def load(task,seed):
    root=Path(task)
    regime,gamma,lmbd=gen.LINEAR_TASKS[task]
    problem=dict(npv.TASK,regime=regime,gamma=gamma,lambda_fail=lmbd)
    specs=gen._split_specs("linear",False,task)
    a=gen.generate_delaunay_dataset(**specs["train"],dtype=torch.float64)
    tr,idx=sparsify(a)
    val=gen.generate_delaunay_dataset(**specs["validation"],dtype=torch.float64)
    path=root/"refs.json"
    if seed is None:
        assert not path.exists()
        npv._freeze_references(tr,path,task=problem)
        print("frozen",task,sha256_file(path))
        return
    refs=npv._read_references(tr,path,task=problem)
    rng=np.random.default_rng(seed)
    order=np.stack([rng.permutation(192) for _ in range(35)])
    meta=dict(task=problem,tag=task,seed=seed,sparse_indices=idx,training_sha256=batch_fingerprint(tr),
              selection_sha256=batch_fingerprint(val),references_sha256=sha256_file(path),
              order_sha256=hashlib.sha256(order.tobytes()).hexdigest())
    info=read(Path("linear_free")/f"pi{seed}/done.json")
    assert meta["order_sha256"]==info["order_sha256"] and idx==info["sparse_indices"]
    return tr,val,refs,order,meta


def fit(method,task,seed,device,cost):
    start=time.monotonic()
    data=load(task,seed)
    tr,val,refs,order,meta=data
    problem=meta["task"]
    path=Path(task)/(method+str(seed)+("_cost_"+device if cost else ""))
    assert not path.exists()
    if method!="np":
        assert device=="cpu"
        train(method,seed,path,cost=cost,uncapped=True,data=data,task=problem)
        return
    torch.manual_seed(100*seed+3)
    # Match construction order and dtype in the locked Suite A sparse training.
    model=model_for(method).to(device)
    if cost:
        npv.EPOCHS=1
    saved=npv._train_one(model,{"train":tr.to(device),"selection":val.to(device)},refs.to(device),seed,path,task=problem)
    assert len(saved["history"])==npv.EPOCHS+1 and saved["checkpoint_sha256"]==sha256_file(path/"best.pt")
    meta.update(method=method,epoch=saved["best_epoch"],steps=npv.EPOCHS*24,ckpt=saved["checkpoint_sha256"],
                seconds=time.monotonic()-start,device=device,params=sum(p.numel() for p in model.parameters()))
    _write_json(path/"done.json",meta)


def evaluate(method,task,seed):
    root=Path(task)/f"{method}{seed}"
    manifest=read(root/"done.json")
    assert sha256_file(root/"best.pt")==manifest["ckpt"]
    assert manifest["method"]==method and (manifest["seed"],manifest["tag"])==(seed,task)
    assert len(read(root/"history.json"))==36
    assert manifest['steps']+sum(len(row.get('skipped',[])) for row in read(root/'history.json'))==840
    assert sha256_file(REF)==ARCHIVE
    problem=manifest["task"]
    model=model_for(method).eval()
    model.uncapped=True
    model.load_state_dict(torch.load(root/"best.pt",weights_only=True,map_location="cpu")["state_dict"])
    specs=gen._split_specs("linear",False,task)
    data=read(REF)["synthetic"][task]
    rows,designs=[],[]
    for split in ("id","ood50","ood100"):
        if split not in specs:
            assert split=="ood100" and task=="suite_h1"
            continue
        d=data[SPLIT_NAMES[split]]
        assert (d["spec"],d["gamma"],d["lambda_fail"])==(specs[split],problem["gamma"],problem["lambda_fail"])
        batch=gen.generate_delaunay_dataset(**specs[split],dtype=torch.float64)
        refs=d["methods"]["Best_Known_Ref"]["per_graph_mean_total"]
        fp=batch_fingerprint(batch)
        for i,(g,ref) in enumerate(zip(npv._chunks(batch,1),refs,strict=True)):
            chart=npv._chart(g,problem)
            t0=time.perf_counter()
            y,_,stats=predict(method,model,g,chart)
            t1=time.perf_counter()
            try:
                row=score(y,g,chart,problem)
            except FloatingPointError as exc:
                if str(exc)!="Kirchhoff mass balance residual exceeds tolerance":
                    raise
                from experiments.baselines.fsnet_linear import max_material_violation
                v=max_material_violation(y,chart).item()
                row=dict(positive=bool((y[chart.edge_mask]>0).all()),residual=v,feasible=False,strict=False,
                         J=None,nominal=None,fault=None,fallbacks=None,score_solves=1,failure=str(exc))
            rows.append(row|stats|dict(split=split,idx=i,task=task,seed=seed,method=method,pool=fp,
                        inputs=batch_fingerprint(g),ref=ref,seconds=t1-t0,scoring_seconds=time.perf_counter()-t1))
            designs.append(y.detach().cpu())
        print(method,task,seed,split,len(rows),flush=True)
    torch.save(designs,root/"designs.pt")
    _write_json(root/"frozen.json",dict(model=manifest,archive=ARCHIVE,rows=rows))


def main():
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=TASKS)
    p.add_argument("step",choices=("refs","cost","train","evaluate"))
    p.add_argument("method",choices=("np","pi","fs","fsbox"),nargs="?",default="np")
    p.add_argument("seed",type=int,choices=range(5),nargs="?",default=0)
    p.add_argument("device",choices=("cpu","cuda"),nargs="?",default="cpu")
    args=p.parse_args()
    enable_strict_determinism(args.seed)
    if args.step=="refs":
        load(args.task,None)
    elif args.step=="evaluate":
        evaluate(args.method,args.task,args.seed)
    else:
        fit(args.method,args.task,args.seed,args.device,args.step=="cost")


if __name__=="__main__":
    main()

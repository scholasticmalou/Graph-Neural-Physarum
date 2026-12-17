"""Time native CDU updates on training channels only. Never use trial weights for evaluation."""
import json
import ast
import argparse
from types import ModuleType
import os
import sys
from time import perf_counter
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

from experiments.coordination.wireless_external import UP, OUT, panel, sha, score
from experiments.coordination.wireless_admm import NOISE, PM, adjacency, REV

os.environ["WANDB_MODE"]="disabled"
sys.path.insert(0,str(UP.resolve()))
sys.modules["bottleneck"]=None
sys.modules["numexpr"]=None
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import GDC
from torch_geometric.utils import from_scipy_sparse_matrix

# Installed torch_scatter wheels target a different torch or GLIBC. Use PyG's
# index-based mean on CPU; check that this task has a bijective Tx assignment.
gnn=ModuleType("core.gnn")
gnn.__file__=str(UP/"core/gnn.py")
code=ast.parse(Path(gnn.__file__).read_text())
imp,=[x for x in code.body if isinstance(x,ast.ImportFrom) and x.module=="torch_scatter"]
imp.module="torch_geometric.utils"
exec(compile(code,gnn.__file__,"exec"),gnn.__dict__)
sys.modules[gnn.__name__]=gnn
from core.modules import PrimalModel, DualModel
from core.trainer import Trainer
from utils import convert_channels, Data_modTxIndex, WirelessDataset, calc_rates
import wandb


def item(h,args):
    a=adjacency(h[None]).float()
    mat=convert_channels(h.T*(NOISE/PM),PM/NOISE,conversion="spectral")
    edge,w=from_scipy_sparse_matrix(sparse.csr_matrix(mat))
    edge,w=GDC().sparsify_sparse(edge_index=edge,edge_weight=w,num_nodes=100,
                                 method="threshold",eps=args.sparse_graph_thresh)
    return Data_modTxIndex(y=torch.ones(100,1),edge_index_l=edge,edge_weight_l=w.float(),
            edge_index=[],edge_weight=[],weighted_adjacency=a[:,:,:,None],
            weighted_adjacency_l=a,transmitters_index=torch.arange(100),num_nodes=100,m=100)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)
    wandb.log=lambda *a,**k:None
    device=os.environ.get("CDU_DEVICE","cpu")
    sys.argv=[sys.argv[0],"--device",device,"--lr_main","0.0001"]
    # The upstream launcher's plotting dependency is unrelated to either update.
    tree=ast.parse((UP/"main.py").read_text())
    tree.body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=="make_parser"]
    scope=dict(argparse=argparse,np=np)
    exec(compile(tree,"main.py","exec"),scope)
    args=scope["make_parser"]()
    args.noise_var,args.P_max,args.use_wandb=NOISE,PM,False
    h,_=panel("train")
    b=args.batch_size
    assert b==256 and args.num_samplers==128
    graphs=[item(x,args) for x in h[:b]]
    idx=torch.arange(100)
    check=torch.rand(100,16,requires_grad=True)
    avg=gnn.scatter(check,idx,dim=0,reduce="mean")
    torch.testing.assert_close(avg,check)
    torch.testing.assert_close(torch.autograd.grad(avg.sum(),check)[0],torch.ones_like(check))
    p=torch.rand(b,100)
    a=torch.cat([g.weighted_adjacency_l for g in graphs])
    r=calc_rates(p.reshape(-1,1)*PM,torch.ones(b*100,1),a,NOISE,args.ss_param).view(b,100)
    expected=score(h[:b],p.double().numpy()[:,None])[:,0,0]
    error=float(abs(expected-r.double().mean(1).numpy()).max())
    assert error<1e-5,error
    print("input pass",error,flush=True)
    primal=PrimalModel(args,device,unrolled=args.unrolled_primal)
    dual=DualModel(args,device)
    optim={"primal":torch.optim.Adam(primal.parameters(),lr=args.lr_main),
           "dual":torch.optim.Adam(dual.parameters(),lr=args.lr_dual_main)}
    trainer=Trainer(primal,dual,optim,device,args)
    duration={}
    for mode,model,bs in [("dual",dual,b),("primal",primal,1)]:
        mult=torch.zeros(getattr(args,mode+"_num_blocks"),1,device=device)
        loader=DataLoader(WirelessDataset(graphs[:bs]),batch_size=bs,shuffle=False)
        elapsed=[]
        for i in range(4):
            before=[p.detach().clone() for p in model.parameters()]
            t=perf_counter()
            _,mult=trainer.train(0,loader,mult,mode=mode)
            if device!="cpu":
                torch.cuda.synchronize()
            elapsed.append(perf_counter()-t)
            assert all(torch.isfinite(p).all() for p in model.parameters())
            assert any(not torch.equal(a,p) for a,p in zip(before,model.parameters()))
            print(mode,i,elapsed[-1],flush=True)
        duration[mode]=elapsed
    estimate=(np.median(duration["dual"][1:])*2000*8+
              np.median(duration["primal"][1:])*79*256)/3600
    record=dict(errors=error,times=duration,estimated_training_hours=estimate,device=device,
                script=sha(__file__),revision=REV,torch=torch.__version__,
                sources={str(p.relative_to(UP)):sha(p) for p in UP.rglob("*.py")})
    (OUT/"cdu_cost.json").write_text(json.dumps(record,indent=2))
    print("projected training h without validation",estimate)


if __name__=="__main__":
    main()

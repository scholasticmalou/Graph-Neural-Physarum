"""Pinned GD-Net and GCN adapters. Import selected classes only, never upstream train loops."""
import ast
import sys
import time
from types import ModuleType

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from experiments.baselines.lp_admission import UPSTREAM,digest
from experiments.baselines.lp_panels import CONFIG

MODELS=("gd","gcn")


def extract(name,symbols,scope=None):
    path=UPSTREAM/name
    assert digest(path)==CONFIG["files"][path.as_posix()]
    tree=ast.parse(path.read_bytes())
    tree.body=[f for f in tree.body if isinstance(f,(ast.ClassDef,ast.FunctionDef)) and f.name in symbols]
    assert sorted(f.name for f in tree.body)==sorted(symbols)
    module=ModuleType("pinned_lp_"+path.stem)
    module.__file__=str(path)
    sys.modules[module.__name__]=module
    module.__dict__.update(dict(torch=torch,nn=nn,F=F,time=time,np=np,**(scope or {})))
    exec(compile(tree,str(path),"exec"),module.__dict__)
    return module


def restore(task,name):
    file="test_gnns.py" if name=="gcn" else "test_model3.py" if task=="packing" else "test_covering.py"
    symbol="restore_feas_covering" if file=="test_gnns.py" and task=="covering" else "restore_feas_LP"
    return getattr(extract(file,[symbol]),symbol)


def gd_reference(task):
    src=UPSTREAM/"model.py"
    assert digest(src)==CONFIG["files"][src.as_posix()]
    # The last definition of x_update_dchannel_channel_g shadows the earlier class.
    mod=ModuleType("pinned_gd")
    mod.__file__=str(src)
    import math
    mod.__dict__.update(torch=torch,nn=nn,time=time,math=math)
    tree=ast.parse(src.read_bytes())
    tree.body=[node for node in tree.body if isinstance(node,ast.ClassDef)]
    exec(compile(tree,str(src),"exec"),mod.__dict__)
    cls=mod.framework_model1dim if task=="packing" else mod.framework_model1dim_covering
    return cls(4,64,5,"dchannel")


def gcn_reference():
    from typing import Dict,List,Optional,Tuple
    from torch_geometric.nn import MessagePassing,Linear
    from torch_geometric.nn.module_dict import ModuleDict
    from torch_geometric.utils import degree
    from torch_geometric.utils.hetero import check_add_self_loops
    from torch_geometric.typing import Adj,EdgeType,NodeType
    from collections import defaultdict
    import warnings
    root="gcns/models/"
    mlp=extract(root+"utils.py",["MLP"],dict(Sequential=nn.Sequential,List=List,Optional=Optional,
        Linear=Linear,BatchNorm1d=nn.BatchNorm1d,ReLU=nn.ReLU,Dropout=nn.Dropout)).MLP
    conv=extract(root+"gcnconv.py",["GCNConv"],dict(MessagePassing=MessagePassing,degree=degree,MLP=mlp)).GCNConv
    hetero=extract(root+"hetero_conv.py",["HeteroConv","group"],dict(
        List=List,Dict=Dict,Tuple=Tuple,Optional=Optional,MessagePassing=MessagePassing,Tensor=torch.Tensor,
        check_add_self_loops=check_add_self_loops,ModuleList=nn.ModuleList,ModuleDict=ModuleDict,
        EdgeType=EdgeType,NodeType=NodeType,Adj=Adj,defaultdict=defaultdict,warnings=warnings)).HeteroConv
    cls=extract(root+"hetero_gnn.py",["BipartiteHeteroGNN","get_conv_layer"],
                dict(GCNConv=conv,MLP=mlp,HeteroConv=hetero)).BipartiteHeteroGNN
    # Non-empty strings are truthy in the upstream launcher. Keep the effective switches.
    return cls("gcnconv",2,0,64,4,1,1,0,True,True,True,True)


class FastGD(nn.Module):
    """Stack the 64 scalar subchannels, masking padded rows after each price evaluation."""
    def __init__(self,base,packing):
        super().__init__()
        self.packing=packing
        self.emb=base.x_emb
        self.y_emb=base.y_emb
        self.read=base.x_out
        self.y_out=base.y_out
        self.ops=nn.ModuleList([layer.x_up.out for layer in base.updates])
        self.weights=nn.ParameterList()
        for layer in base.updates:
            up=layer.x_up
            groups=[(up.xup,("t1","t2","t3")),(up.xupg,("t4","t5","t6"))]
            p=torch.stack([torch.cat([getattr(c,k).reshape(1) for c in group]) for group,keys in groups for k in keys])
            self.weights.append(nn.Parameter(p.detach().clone()))

    def forward(self,a,rows,cols):
        mu=(rows.sum(1)*a.amax((1,2))/CONFIG["epsilon"]).log()/CONFIG["epsilon"]
        x=self.emb((cols.to(a)*float(not self.packing)).unsqueeze(-1))
        sign=1. if self.packing else -1.
        for w,op in zip(self.weights,self.ops):
            y=(F.elu(sign*mu[:,None,None]*(a@x-1.))+1.)*rows[...,None]
            price=(sign*(a.transpose(1,2)@y-1.)).unsqueeze(-1)
            u,v,r,i,j,k=w.unbind()
            f=((torch.sigmoid(price*v+r)+torch.sigmoid(price*v-r)-1.)*u).sum(-1)*x
            g=((torch.sigmoid(price*j+k)-torch.sigmoid(k))*i).sum(-1)
            x=F.leaky_relu(op(x+f+g))*cols[...,None]
        return self.read(x).squeeze(-1)*cols


def pack(data,device,dtype=torch.float32):
    m=max(len(a) for a,_ in data)
    n=max(len(y) for _,y in data)
    a=np.zeros((len(data),m,n))
    y=np.zeros((len(data),n))
    for i,(v,sol) in enumerate(data):
        a[i,:len(v),:len(sol)]=v
        y[i,:len(sol)]=sol
    shape=torch.tensor([v.shape for v,_ in data],device=device)
    mask=[torch.arange(dim,device=device)[None]<shape[:,k,None] for k,dim in enumerate([m,n])]
    return (torch.as_tensor(a,dtype=dtype,device=device),*mask,torch.as_tensor(y,dtype=dtype,device=device))


def graph(a,rows,cols,relation="to"):
    # Distinct graphs are a disjoint union. Allocate the appended objective node in each.
    m=rows.sum(1)
    n=cols.sum(1)
    i,r,c=(a!=0).nonzero(as_tuple=True)
    edge_value=a[i,r,c]
    obj,var=cols.nonzero(as_tuple=True)
    offset=(m+1).cumsum(0)-m-1
    src=torch.cat([r+offset[i],m[obj]+offset[obj]])
    dst=torch.cat([c+(n.cumsum(0)-n)[i],torch.arange(len(obj),device=a.device)])
    edge=torch.stack([src,dst])
    val=torch.cat([edge_value,a.new_ones(len(obj))])[:,None]
    cons=a.new_zeros((int((m+1).sum()),2))
    cons[offset+m]=1.
    assert int(src.max())<len(cons)
    x=dict(cons=cons,vals=a.new_zeros((len(obj),2)))
    cv=("cons",relation,"vals")
    vc=("vals",relation,"cons")
    return x,{cv:edge,vc:edge.flip(0)},{cv:val,vc:val}


def infer(model,batch,relation="to"):
    a,rows,cols,_=batch
    if isinstance(model,FastGD):
        return model(a,rows,cols)
    out=model(graph(a,rows,cols,relation))[0][:,-1]
    return torch.zeros_like(batch[-1]).masked_scatter(cols,out)


def build(task,name):
    if name=="gd":
        return FastGD(gd_reference(task),task=="packing")
    if name!="gcn":
        raise ValueError(name)
    return gcn_reference()


def raw_gd(base,a,packing):
    m,n=a.shape
    x=a.new_full((n,1),float(not packing))
    y=a.new_zeros((m,1))
    mu=(m*a.max()/.2).log()/.2
    return base(a,x,y,mu)[0].squeeze(-1)

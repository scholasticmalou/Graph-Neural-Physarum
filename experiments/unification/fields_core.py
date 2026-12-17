"""Frozen imports, data and training schedule for U10."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import os
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
U8=Path(os.environ["GENFP_U8"])
sys.path.insert(0,str(U8))
from goal_core import digest, read, save, make, graph, path, U3
import goal_core
import goal_fit
import goal_eval
import src
src.__path__.append(str(HERE))
from src.genfp_field_coordinates import COORDINATES, FieldDrive, field_coordinates, EPSILON
from src.genfp_response import Response, Equilibrium, Objects, Field
from src.genfp_goal import condition
from src.material_coordinates import MaterialCoordinates
from common_domains import topology

FIT=HERE/"fit"
SPEC="GENFP_U10_FIELDS_2026-12-16.md"


def pin():
    assert __debug__ and goal_eval.seal()==read(U8/"paired/seal.json")["lock"]
    assert digest(U8/"fit/seal.json")=="576f2b6bdc29f11a4ad19067ed67175fbe637b7709cb6a12f4d7aef8f8fec3e5"
    assert digest(U8/"paired/seal.json")=="2ea8a8b073f8032c455c11c1a20b19de8da535ed1488568bf2b8f2a4deea538c"
    assert digest(U8/"transfer/seal.json")=="3cebeb89620ee89f73e95f09bc3c0f4ee6100da9a860c0b73322c135b5c69ed3"
    return dict(parent=goal_eval.seal(),files={f:digest(HERE/f) for f in
          (SPEC,"fields_core.py","fields_gate.py","fields_fit.py","genfp_field_coordinates.py")})


def model(seed,arm,device="cpu",trained=False):
    net=goal_core.model(seed,"early")
    net.drive=FieldDrive(net.drive,arm)
    if trained:
        key=arm+str(seed)
        checkpoint=FIT/key/"end.pt"
        assert read(FIT/"seal.json")["models"][key]==digest(checkpoint)
        net.drive.residual.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
        net.eval().requires_grad_(False)
    return net.to(device)


def star(size,device="cpu"):
    if size==3:
        bc=[[0.,2.,4.],[2.,0.,4.]]
        load=3.
        w=[1.,1.,0.,0.]
        bc=bc*2
    else:
        assert size==6
        bc=[[97.,98.,103.,101.,101.,100.],[175.,50.,25.,125.,125.,100.]]
        load=60.
        w=[0.,0.]
    def tensor(a):
        return torch.tensor(a,device=device,dtype=torch.float64)
    b=tensor(bc)
    n=len(b)
    p=torch.cat([b.mean(1,True)+load/size,b],1)
    dp=p[:,:1]-b
    fixed=torch.ones_like(p,dtype=torch.bool)
    fixed[:,0]=False
    endpoints=torch.stack([torch.zeros(size,dtype=torch.long),torch.arange(1,size+1)]).to(device)
    edges=torch.ones_like(b,dtype=torch.bool)
    top=topology(endpoints[None].expand(n,-1,-1),edges,torch.ones_like(fixed),fixed)
    k=torch.ones_like(dp)
    co=MaterialCoordinates(k,k.sum(1),edges,1.,.2,3.)
    r=Response(top,k,size*k,size*k,dp)
    z=Field(dp,p)
    j=torch.zeros_like(p)
    j[:,0]=load
    pair=r.linear_reference(z,j)
    obj=Objects(False,torch.zeros_like(fixed),p,p*0+1.,-1.)
    eq=Equilibrium(top,obj,z,pair,r,top.admissible_closure)
    return condition(eq,tensor(w),j/(load*10)),k/size,co


@torch.no_grad()
def inspect_star(net,size,device="cpu"):
    eq,x,co=star(size,device)
    prior,residual,_=net.drive.parts(eq.transport,x,eq.top.edge_mask)
    inc=net.drive(eq.transport,x,eq.top.edge_mask)
    y,_,d=net(eq,co,x)
    vals=dict(prior=prior,residual=residual,increment=inc,s=d["s"],f=d["f"],p=d["proposal"],y=y)
    rows=[]
    for i,w in enumerate(eq.transport.power_weight.tolist()):
        sign=(1 if i%2==0 else -1)*(1-2*w)
        rows.append(dict(size=size,env="AB"[i%2],w=w,ideal=sign,
                         **{k:float(v[i,0]-v[i,1]) for k,v in vals.items()}))
    return rows

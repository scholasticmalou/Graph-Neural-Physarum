"""Synthetic paired function tasks on one common physical network."""
import os
import sys
from pathlib import Path
import json
import numpy as np
from scipy.spatial import Delaunay
import torch

HERE=Path(__file__).resolve().parent
U3=Path(os.environ["GENFP_U3"])
sys.path.insert(0,str(U3))
import src
src.__path__.append(str(HERE))
from common_domains import digest, topology
from src.material_coordinates import MaterialCoordinates
from src.genfp_goal import condition, ModulatedDrive
from src.genfp_unified import GenFP
from src.genfp_response import Equilibrium, Field, Objects, Response

SPEC="GENFP_U8_FUNCTION_2026-12-16.md"
FIT=HERE/"fit"
ARMS=("late","early")
EPOCHS=16


def save(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def proof():
    prior=read(U3/"checks.json")["proof"]
    assert digest(U3/"output/sealed.json")=="65c1e24027b76f5372f9db52315fb49f339ed0d976f139d325eb19286a0b56a7"
    assert all(digest(U3/f)==h for f,h in prior.items())
    return dict(parent=digest(U3/"checks.json"),code={f:digest(HERE/f) for f in
           (SPEC,"genfp_goal.py","goal_core.py","goal_gate.py","goal_fit.py")})


def model(seed,arm,device="cpu",trained=False):
    torch.manual_seed(612160+seed)
    net=GenFP().double()
    net.load_state_dict(torch.load(U3/f"local{seed}.pt",map_location="cpu",weights_only=True))
    net.eval().requires_grad_(False)
    if arm!="parent":
        assert arm in ARMS
        net.drive=ModulatedDrive(net.drive,arm=="early").double()
        if trained:
            key=f"{arm}{seed}"
            path=FIT/key/"end.pt"
            assert read(FIT/"seal.json")["models"][key]==digest(path)
            net.drive.residual.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return net.to(device)


def graph(seed,n):
    loc=np.random.default_rng(seed).random((n,2))
    tri=Delaunay(loc).simplices
    edges=np.unique(np.sort(np.column_stack([tri.ravel(),np.roll(tri,1,axis=1).ravel()]),axis=1),axis=0)
    length=np.linalg.norm(loc[edges[:,0]]-loc[edges[:,1]],axis=1)
    anchors=loc[:,0].argmin(),loc[:,0].argmax()
    other=np.delete(np.arange(n),anchors)
    source=np.random.default_rng(seed+50000).permutation(other)[:3]
    allowed=np.setdiff1d(other,source)
    sensor=allowed[np.argmin(np.linalg.norm(loc[allowed]-loc[source[2]],axis=1))]
    q=np.zeros(n)
    q[source]=[9.,6.,3.]
    return edges,length/length.mean(),anchors,q,sensor


class Panel:
    def __init__(self,items,guard,weight,device="cpu"):
        n=len(items[0][3])
        b=len(items)
        e=max(len(t[0]) for t in items)
        def tensor(z,dt=torch.float64):
            return torch.as_tensor(np.asarray(z),device=device,dtype=dt)
        idx=tensor([np.pad(z[0],((0,e-len(z[0])),(0,0))).T for z in items],torch.long)
        length=tensor([np.pad(z[1],(0,e-len(z[1])),constant_values=0.) for z in items])
        edge=length>0
        self.x=length/length.sum(1,True)
        self.co=MaterialCoordinates(length.masked_fill(~edge,1.),length.sum(1),edge,1.,.2,3.)
        self.w=tensor(weight)
        self.j=tensor([z[3] for z in items])
        self.nodal=self.j/self.j.sum(1,True)/10
        anchor=tensor([z[2] for z in items],torch.long)
        self.base=torch.zeros_like(self.j).scatter(1,anchor[:,1:],10.)
        fixed=torch.zeros_like(self.j,dtype=torch.bool).scatter(1,anchor,True)
        self.top=topology(idx,edge,torch.ones_like(fixed),fixed)
        probe=tensor([z[4] for z in items],torch.long)[:,None]
        mask=torch.zeros_like(fixed).scatter(1,probe,True)&tensor(guard,torch.bool)[:,None]
        self.probe=probe
        self.scale=torch.full_like(self.j,10.)
        self.obj=Objects(False,mask,torch.zeros_like(self.j),self.scale,-1.,1e-6)
        with torch.no_grad():
            eq,p,u=self.solve(self.x,False)
            self.p0,self.u0=p,u
            self.obj=Objects(False,mask,eq.state.p+.2,self.scale,-1.,1e-6)

    def solve(self,x,reference=True):
        k=self.co.to_native(x).masked_fill(~self.top.edge_mask,0.)/self.co.lengths
        slope=k/x.masked_fill(~self.top.edge_mask,1.)
        r=Response(self.top,k,slope,slope,None)
        rhs=self.j-r.net(k*r.drop(self.base))
        p=self.base+torch.cholesky_solve(rhs[...,None],r.L).squeeze(2)
        dp=r.drop(p)
        r.multiplier=dp
        q=k*dp
        field=Field(q,p)
        if reference:
            pair=r.linear_reference(field,self.j)
        else:
            from src.genfp_functional import TransportPair
            pair=TransportPair(q,dp,q,dp)
        eq=Equilibrium(self.top,self.obj,field,pair,r,self.top.admissible_closure)
        return condition(eq,self.w,self.nodal),(q*dp).sum(1),(p*self.nodal).sum(1)*10

    def score(self,p,u):
        return self.w*(p/self.p0).log()+(1-self.w)*(u-self.u0)/10


def make(items,guard,weights=(1.,0.),device="cpu"):
    return Panel(items*len(weights),list(guard)*len(weights),np.repeat(weights,len(items)),device)


def path(panel,net,keep=False):
    x=panel.x
    state=None
    trace=[]
    bill=np.zeros(3,dtype=int)
    for t in range(16):
        eq,p,u=panel.solve(x,t!=15)
        delta=((eq.state.p-eq.service.limit)*eq.service.mask).amax(1)
        row=dict(power=p,potential=u,violation=delta,gain=-panel.score(p,u))
        if keep:
            row["x"]=x
        trace.append(row)
        if t<15:
            y,state,out=net(eq,panel.co,x,state)
            if t==0:
                first=dict(s=out["s"],f=out["f"],p=out["proposal"],theta=out["theta"],y=y,
                           alpha=out["alpha"],hidden=state.hidden)
            c=eq.response.calls
            bill+=[c["forward"],c["transpose"],c["reference"]]
            x=y
    assert tuple(bill)==(60*len(x),30*len(x),15*len(x))
    data={k:torch.stack([z[k] for z in trace]) for k in trace[0]}
    loss=4*torch.tanh(data["violation"][1:]/10)-data["gain"][1:]
    return loss.mean(),data,first


def batches(seed):
    rng=np.random.default_rng(816100+seed)
    source=[graph(816000+i,24) for i in range(64)]
    for epoch in range(EPOCHS):
        for ids in rng.permutation(64).reshape(4,16):
            guard=(ids+epoch)%2==0
            yield dict(epoch=epoch+1,ids=ids.tolist(),guard=guard.tolist()),make([source[i] for i in ids],guard)

"""Input-only KL verification. EPANET in native units vs. project GGA in SI."""
from collections import defaultdict
import ctypes as ct
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

import networkx as nx
import numpy as np
import torch

import hanoi_hydraulics as hw
from material_coordinates import MaterialCoordinates

ROOT = Path(__file__).resolve().parent
INPUT = "93c30d5230e86b066f93f4bfc48eea259c26a020009510cafb5f6a2a470847bb"
WHEEL = "d837f05a899ccc33beaea5035500150e5ad96d070954929f506d19cf56b15972"
GPM = .003785411784 / 60.
FT, INCH = .3048, .0254


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def intake(inp):
    sections = defaultdict(list)
    for raw in inp.read_text(encoding="ascii").splitlines():
        line=raw.partition(";")[0].strip()
        if not line:
            continue
        if line.startswith("["):
            section=line.strip("[]").upper()
        else:
            sections[section].append(line.split())
    if set(sections)-set("TITLE JUNCTIONS RESERVOIRS PIPES ENERGY REACTIONS TIMES REPORT OPTIONS COORDINATES VERTICES BACKDROP".split()):
        raise ValueError("Unsupported active controls, patterns, equipment or data")
    options={" ".join(row[:-1]).upper():row[-1].upper() for row in sections["OPTIONS"]}
    assert options["UNITS"]=="GPM" and options["HEADLOSS"]=="H-W"
    assert float(options["DEMAND MULTIPLIER"])==1.
    jct,res,pipes=(sections[k] for k in ("JUNCTIONS","RESERVOIRS","PIPES"))
    assert (len(jct),len(res),len(pipes))==(935,1,1274)
    assert all(len(r)==3 for r in jct) and len(res[0])==2
    ids=sorted([r[0] for r in jct+res],key=int)
    assert len(set(ids))==len(ids)
    graph=nx.MultiGraph()
    graph.add_nodes_from(ids)
    for key,u,v,L,d,C,minor,status in pipes:
        assert float(minor)==0 and status.lower()=="open" and min(map(float,(L,d,C)))>0
        assert u!=v and u in graph and v in graph
        graph.add_edge(u,v)
    assert nx.is_connected(graph) and len(set(r[0] for r in pipes))==len(pipes)
    return jct,res,pipes,ids


def si_case(rows, dst):
    jct,res,pipes,_ = rows
    lines=["[JUNCTIONS]"]
    lines += [f"{key} {float(h)*FT:.17g} {float(q)*GPM*1e3:.17g}" for key,h,q in jct]
    lines += ["[RESERVOIRS]",f"{res[0][0]} {float(res[0][1])*FT:.17g}","[PIPES]"]
    lines += [f"{key} {u} {v} {float(L)*FT:.17g} {float(d)*INCH*1e3:.17g} {C} 0 OPEN"
              for key,u,v,L,d,C,_,_ in pipes]
    lines += ["[OPTIONS]","UNITS LPS","HEADLOSS H-W","[END]"]
    dst.write_text("\n".join(lines)+"\n",encoding="ascii")
    g,meta=hw.load_epanet_wdn(dst,dtype=torch.float64,p_min_m=20.)
    assert g.num_scenarios==1 and meta["num_nodes"]==936 and meta["num_edges"]==1274
    return g,meta


def epanet(lib,inp,report,rows,tight):
    """Read EN_HEAD (ft), EN_DEMAND and EN_FLOW (US gal/min), not pressure in psi."""
    project=ct.c_void_p()
    assert lib.EN_createproject(ct.byref(project))==0
    def call(name,*args):
        err=getattr(lib,"EN_"+name)(project,*args)
        if err:
            raise RuntimeError((name,err))
    def index(table,key):
        i=ct.c_int()
        call("get"+table+"index",key.encode(),ct.byref(i))
        return i.value
    def values(table,idx,code):
        x=ct.c_double()
        f=getattr(lib,"EN_get"+table+"value")
        vals=[]
        for i in idx:
            if f(project,i,code,ct.byref(x)):
                raise ValueError((table,i,code))
            vals.append(x.value)
        return np.array(vals)
    try:
        call("open",bytes(inp),bytes(report),b"")
        if tight:
            call("setoption",1,ct.c_double(1.e-7))  # EN_ACCURACY
        _,_,pipes,ids=rows
        nodes=[index("node",k) for k in ids]
        links=[index("link",p[0]) for p in pipes]
        for i,row in zip(links,pipes):
            u,v=ct.c_int(),ct.c_int()
            call("getlinknodes",i,ct.byref(u),ct.byref(v))
            assert (u.value,v.value)==(index("node",row[1]),index("node",row[2]))
        call("openH")
        call("initH",0)
        times,head,flow,demand=[],[],[],[]
        t=ct.c_long()
        while True:
            call("runH",ct.byref(t))
            times.append(t.value)
            head.append(values("node",nodes,10)*FT)
            flow.append(values("link",links,8)*GPM)
            demand.append(values("node",nodes,9)*GPM)
            call("nextH",ct.byref(t))
            if t.value==0:
                break
        call("closeH")
        call("close")
        assert times==list(range(0,86401,1800))
        return np.stack(head),np.stack(flow),np.stack(demand),np.array(times)
    finally:
        lib.EN_deleteproject(project)


def norm(a):
    return float(abs(a).max())


def check(raw, g, z):
    head,flow,demand,times=raw
    user=g.effective_res_mask()[0].logical_not().numpy()
    h,q=z["H"][0,0].numpy(),z["Q"][0,0].numpy()
    demand0=g.demands[0,0].numpy()
    dh,dq=head[0]-h,flow[0]-q
    stats=dict(samples=len(times),time_head_m=norm(head-head[0]),time_flow_m3s=norm(flow-flow[0]),
               time_demand_m3s=norm((demand-demand[0])[:,user]),input_demand_m3s=norm((demand[0]-demand0)[user]),
               head_m=norm(dh),flow_m3s=norm(dq),timewise_head_m=norm(head-h),timewise_flow_m3s=norm(flow-q))
    stats["pass"] = (stats["time_head_m"]<=1.e-3 and stats["time_flow_m3s"]<=1.e-6 and
                     stats["time_demand_m3s"]<=1.e-10 and stats["input_demand_m3s"]<=1.e-10 and
                     stats["timewise_head_m"]<=.02 and stats["timewise_flow_m3s"]<=1.e-5)
    return stats


def main():
    assert __debug__
    torch.set_num_threads(1)
    inp=ROOT/"kl.inp"
    wheel=ROOT/"wntr-1.3.2-cp312-cp312-manylinux2014_x86_64.whl"
    assert digest(inp)==INPUT and digest(wheel)==WHEEL
    rows=intake(inp)
    out=ROOT/"kl"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        folder=Path(tmp)
        with zipfile.ZipFile(wheel) as archive:
            lib=ct.CDLL(archive.extract("wntr/epanet/libepanet/linux-x64/libepanet22.so",folder))
        ver=ct.c_int()
        assert lib.EN_getversion(ct.byref(ver))==0 and 20200<=ver.value<20300
        g,meta=si_case(rows,folder/"kl_si.inp")
        d=meta["d_inp_m"][None]
        co=MaterialCoordinates(g.lengths,g.budget,g.edge_mask,hw.HANOI_COST_GAMMA,*meta["d_box_m"],
                               coefficient=hw.HANOI_COST_COEFF)
        actual=co.to_shares(d)
        equal=g.lengths/g.lengths.sum(1,True)
        co.require_feasible(actual)
        co.require_feasible(equal)
        torch.testing.assert_close(co.to_native(actual),d)
        z=hw.solve_hazen_williams(d,g,return_tangent=True)
        mass=float(z["max_mass_residual"])
        loss=float(z["max_hl_residual"])
        data=dict(source=INPUT,wheel=WHEEL,epanet=ver.value,script=digest(Path(__file__)),
                  code={k:digest(ROOT/k) for k in ("hanoi_hydraulics.py","material_coordinates.py")},
                  si=digest(folder/"kl_si.inp"),nodes=g.num_nodes,pipes=g.num_edges,
                  demand_m3s=meta["total_demand_m3s"],box_m=meta["d_box_m"],budget=meta["target_budget_usd"],
                  diameter_m=meta["d_inp_range_m"],uniform_diameter_m=float(co.to_native(equal)[0,0]),
                  minimum_pressure_head_m=float(z["min_pressure"].min()),
                  mass_m3s=mass,loss_m=loss,bridges=meta["num_bridges"])
        raw={}
        for tight in (False,True):
            label = "tight" if tight else "native"
            values = epanet(lib,inp,folder/(label+".rpt"),rows,tight)
            data[label]=check(values,g,z)
            raw.update({label+"_"+k:v for k,v in zip(("H","Q","D","time"),values)})
            if data[label]["pass"]:
                break
        np.savez_compressed(out/"physical.npz",**raw,H=z["H"].numpy(),Q=z["Q"].numpy(),
                            nodes=rows[3],pipes=[r[0] for r in rows[2]])
        data["physical"]=digest(out/"physical.npz")
        data["pass"]=data[label]["pass"] and mass<=1.e-8 and loss<=1.e-7
        assert digest(inp)==INPUT
        (out/"report.json").write_text(json.dumps(data,indent=2,allow_nan=False))
        print(json.dumps(data))


if __name__=="__main__":
    main()

"""Input-only audit. Read public data as text, never execute a source repository."""
import csv
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import zipfile

import networkx as nx
import numpy as np

from fetch_sources import BASE, SOURCES, GRID_SHA

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.ieee_grid import _parse_matlab_matrix


def sha(data):
    return hashlib.sha256(data).hexdigest()


def files(name):
    path=BASE/"sources"/(name+".zip")
    assert sha(path.read_bytes())==json.loads((BASE/"sources.json").read_bytes())[name]["sha256"]
    with zipfile.ZipFile(path) as packet:
        assert packet.comment.decode()==SOURCES[name][1]
        for item in packet.namelist():
            if item.lower().endswith(("network.dat","networknew.dat","model.etms")):
                yield item.split("/",1)[1], packet.read(item)


def parse_vessels(data):
    # Some originals contain corrupted text before the boundary header; numerical
    # records are read strictly by section counts, never by skipping bad rows.
    lines=[s.strip() for s in data.decode("utf-8-sig",errors="replace").splitlines() if s.strip()]
    ne=int(lines[6].split()[0])
    edges=[s.split() for s in lines[8:8+ne]]
    nn=int(lines[8+ne].split()[0])
    points=[s.split() for s in lines[10+ne:10+ne+nn]]
    nb=int(lines[10+ne+nn].split()[0])
    header=next(i for i in range(11+ne+nn,len(lines)) if "bctyp" in lines[i].lower())
    boundary=[s.split() for s in lines[header+1:]]
    assert len({r[0] for r in edges})==ne and len({r[0] for r in points})==nn
    assert len({r[0] for r in boundary})==len(boundary)
    coords={int(row[0]):tuple(map(float,row[1:4])) for row in points}
    graph=nx.MultiGraph()
    graph.add_nodes_from(coords)
    net=defaultdict(float)
    rows=[]
    for _,kind,u,v,d,q,h,*_ in edges:
        i,j=int(u),int(v)
        assert i in coords and j in coords and i!=j
        dia,flow,hd=map(float,(d,q,h))
        length=math.dist(coords[i],coords[j])
        graph.add_edge(i,j)
        net[i]+=flow
        net[j]-=flow
        rows.append([i,j,dia,flow,hd,length,int(kind)])
    bc={int(row[0]):(int(row[1]),float(row[2])) for row in boundary}
    assert bc.keys()<=coords.keys()
    x=np.array(rows)
    assert np.isfinite(x).all()
    d,q,h=x[:,2:5].T
    target=(d<=10)&(np.abs(q)>=.2)
    anchors={k for k,(typ,v) in bc.items() if typ==0}
    segments=sorted((min(i,j),max(i,j)) for i,j in graph.edges())
    signature=sha(json.dumps(dict(points=sorted(coords.items()),segments=segments)).encode())
    defects=[abs(net[k]-val) for k,(typ,val) in bc.items() if typ==2]
    return dict(nodes=nn,edges=ne,components=nx.number_connected_components(graph),
        no_pressure=sum(not anchors.intersection(c) for c in nx.connected_components(graph)),
        boundary=len(bc),declared=nb,boundary_count_ok=len(bc)==nb,types=dict(Counter(typ for typ,v in bc.values())),
        missing_terminals=sum(graph.degree(i)==1 and i not in bc for i in graph),
        duplicate_edges=ne-len(set(segments)),short=int((x[:,5]<1).sum()),
        dmin=d.min(),dmax=d.max(),out_of_box=int(((d<3.5)|(d>60)).sum()),
        hd_legacy_clip=int(((h<.05)|(h>.65)).sum()),zero_hd=int((h==0.).sum()),
        target_by_legacy_rule=int(target.sum()),all_flows_zero=bool((q==0.).all()),
        max_internal_imbalance=max((abs(net[i]) for i in graph if i not in bc),default=None),
        max_known_flow_error=max(defects,default=None),geometry=signature,
        flow_header="absolute" if "nl/min" in lines[7].lower() else "relative_or_unspecified"),rows,bc,coords


def audit_micro():
    report=[]
    grouping={"Brain":"brain49","Tumor1998":"r3230","TumorLowDensity":"ld93",
              "Tumor_FaDu1012":"fadu","Network.dat":"brain49"}
    for repo in ("flow","greens","greens_gpu"):
        for name,data in files(repo):
            cluster = grouping[name.split("/")[0]] if repo=="greens" else (
                "coronary" if repo=="flow" and name.startswith("Current/") else "brain_610")
            row,edges,bc,points = parse_vessels(data)
            report.append(dict(repo=repo,file=name,cluster=cluster,sha256=sha(data),**row))
            # Preserve the raw HD and flow signs. Do not label these as independently measured.
            if cluster=="fadu":
                np.savez_compressed(BASE/"sources/fadu_input.npz",edges=edges,
                                    nodes=[[k,*v] for k,v in points.items()],
                                    boundary=[[k,*v] for k,v in bc.items()])
    assert len(report)==10
    groups=defaultdict(set)
    for row in report:
        groups[row["geometry"]].add(row["cluster"])
    assert all(len(s)==1 for s in groups.values())
    return report


def declarations(text, kind):
    # Read the simple scalar reference fields of ESATAN records only.
    pattern=r"(?m)^\s*(?:([\w:]+)\s*=\s*)?"+kind+r"\s*\((.*?)\);"
    for name, block in re.findall(pattern,text,re.S):
        fields = {k:v.strip().strip('"') for k,v in
                  re.findall(r"(?m)^\s*(\w+)\s*=\s*([^,\n]+)",block)}
        yield name, fields


def audit_thermal():
    result=[]
    for path, data in files("thermal"):
        text=re.sub(r"/\*.*?\*/","",data.decode("latin1"),flags=re.S)
        nodes=dict(declarations(text,"NON_GEOMETRIC_THERMAL_NODE"))
        links=list(declarations(text,"CONDUCTIVE_CONDUCTOR"))
        faces=list(declarations(text,"DEFINE_CONDUCTIVE_INTERFACE"))
        names=Counter(f["connect_type"] for _,f in faces)
        records=[]
        categories=Counter()
        ref_graph=nx.MultiGraph()
        for key,attr in links:
            a,b = (attr[k+"_reference"] for k in ("source","destination"))
            v=attr["conductor_override"]
            try:
                value=float(v)
                status="positive" if value>0 else "derived" if {"shape_factor","conductivity"}<=attr.keys() else "unset"
            except ValueError:
                status="expression"
            categories[status]+=1
            ref_graph.add_edge(a,b)
            records.append(dict(id=key,src=a,dst=b,encoding=status,raw=v,shape=attr.get("shape_factor"),
                         conductivity=attr.get("conductivity"),two_explicit_nodes=a in nodes and b in nodes))
        result.append(dict(file=path,sha256=sha(data),non_geometric_nodes=len(nodes),
             unique_node_ids=len({t["node_number"] for t in nodes.values()}),conductors=len(links),
             convective=len(list(declarations(text,"CONVECTIVE_CONDUCTOR"))),
             interfaces=dict(names),coefficients=dict(categories),
             time_properties=sum(p.get("dependence")=="TIME" for _,p in declarations(text,"DEFINE_PROPERTY")),
             reference_labels=len(ref_graph),reference_components=nx.number_connected_components(ref_graph),
             links_between_explicit_nodes=sum(v["two_explicit_nodes"] for v in records)))
        if path=="cubesat/v5/v5.2/model.etms":
            assert len(links)==181 and len(faces)==484
            with (BASE/"sources/v52_references.csv").open("w",newline="",encoding="utf8") as f:
                writer=csv.DictWriter(f,fieldnames=records[0],lineterminator="\n")
                writer.writeheader()
                writer.writerows(records)
    return result


def audit_grid():
    p=BASE/"sources/case1888rte.m"
    assert sha(p.read_bytes())==GRID_SHA
    bus,lines,gen=(_parse_matlab_matrix(p.read_text(encoding="utf8"),f) for f in ("bus","branch","gen"))
    active=lines[lines[:,10]>0]
    graph=nx.Graph()
    graph.add_nodes_from(bus[:,0].astype(int))
    graph.add_edges_from(active[:,:2].astype(int))
    assert len(graph)==len(bus)
    return dict(nodes=len(bus),generators=len(gen),active=len(active),corridors=graph.number_of_edges(),
                components=nx.number_connected_components(graph),nonpositive_x=int((active[:,3]<=0).sum()),
                small_x=int((abs(active[:,3])<1.e-4).sum()),phase_shifters=int((active[:,9]!=0).sum()),
                nonunity_ratio=int((~np.isin(active[:,8],[0,1])).sum()),slack_count=int((bus[:,1]==3).sum()))


def main():
    assert __debug__
    result=dict(micro=audit_micro(),thermal=audit_thermal(),grid=audit_grid())
    result["derived"]={f:sha((BASE/"sources"/f).read_bytes()) for f in ("fadu_input.npz","v52_references.csv")}
    (BASE/"intake.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for r in result["micro"]:
        print(r["cluster"],r["edges"],r["types"],r["geometry"][:10])
    print(next(t for t in result["thermal"] if "v5.2" in t["file"]))
    print(result["grid"])


if __name__=="__main__":
    main()

"""Metadata audit only. No simulator, network training, or new holdout evaluation."""
import csv
from hashlib import sha256, sha1
from pathlib import Path
import json
import xml.etree.ElementTree as ET

import networkx as nx

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT/"outputs/phase2_5_expansion"
DEST = ROOT/"data/GENFP_SOURCE_INVENTORY_2026-12-16.csv"
WDS_BLOBS = dict(balerma="9052435a67678042a6e7bb5c18b3c275785d1351",
                 modena="76e2327cb011cf9b117027c9a7bea20ca858acdb",
                 pescara="8bc9ea834f51db9ed6bc94ce65d89c447e4304e3",
                 zhijiang="119762e4f22d66efb76e98165eae89e1d8fa0b1c",
                 anytown="ee3007316e4f273e75bda3ec3e6222049d74305f",
                 area_a="a76421b268d1bd7df0884fc019a1f8c6b45489ca",
                 kl="d3d495df917f78367a5772ed6c5650bcb2251c41")
WDS_URL = "https://github.com/inaamashraf/SPIGNNs_for_WDSs/blob/f587d3b5d29bbef8f9c9f66fca552af4894c13bb/wds/"


def raw(f):
    for base in (ROOT,ROOT.parents[1]):
        p = base/"archive/raw_data"/f
        if p.exists():
            return p
    raise FileNotFoundError(f)


def label(domain,key,n,m,kind,path,**extra):
    return dict(domain=domain,name=key,nodes=n,edges=m,role=kind,source_file=path.name,
                file_sha256=sha256(path.read_bytes()).hexdigest(),**extra)


def water(key):
    p = raw("Hanoi.inp" if key=="hanoi" else f"epanet_wdn/{key}.inp")
    data = p.read_bytes()
    section = {}
    cur = ""
    for line in data.decode("latin1").splitlines():
        body = line.split(";")[0].strip()
        if body.startswith("["):
            cur = body.strip("[]").lower()
        elif body:
            section.setdefault(cur,[]).append(body.split())
    def count(k):
        return len(section.get(k,[]))
    options = {v[0].lower():v[1] for v in section["options"] if len(v)>1}
    n = count("junctions")+count("reservoirs")+count("tanks")
    role = "case" if key in ("hanoi","pescara","modena","zhijiang","balerma") else "unused"
    url,match = "",""
    if key in WDS_BLOBS:
        def blob(b):
            return sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
        match = "bytes" if blob(data)==WDS_BLOBS[key] else "lf_only"
        if match!="bytes":
            assert blob(data.replace(b"\r\n",b"\n"))==WDS_BLOBS[key]
        url = WDS_URL+key+"/toy/"+key+".inp"
    if role=="case":
        info = json.loads((EXP/"multi_wdn_results.json").read_bytes())["cities"][key]
        assert (n,count("pipes"))==(info["num_nodes"],info["num_edges"])
    return label("water",key,n,count("pipes"),role,p,edge_units="pipes",reservoirs=count("reservoirs"),
                 pumps=count("pumps"),valves=count("valves"),units=options["units"],match=match,
                 public_version=url,git_blob=WDS_BLOBS.get(key,""))


def build():
    rows,graphs = [],{}
    nets = json.loads((EXP/"sndlib26_results.json").read_bytes())["networks"]
    for key,v in nets.items():
        p = raw("sndlib_xml/sndlib-networks-xml/"+key+".xml")
        xml = ET.parse(p).getroot()
        g = nx.Graph((r.findtext("{*}source"),r.findtext("{*}target")) for r in xml.findall(".//{*}link"))
        g.remove_edges_from(list(nx.selfloop_edges(g)))
        assert (len(g),g.number_of_edges())==(v["num_nodes"],v["num_edges"])
        match = next((k for k,h in graphs.items() if nx.is_isomorphic(h,g)),key)
        graphs[key]=g
        rows.append(label("SNDlib",key,len(g),g.number_of_edges(),"case",p,
                          shape=match,demands=len(xml.findall(".//{*}demand"))))
    assert len({x["shape"] for x in rows})==25 and nx.utils.graphs_equal(graphs["norway"],graphs["sun"])
    grids = json.loads((EXP/"ieee_grid_results.json").read_bytes())["cases"]
    for key,v in grids.items():
        p = raw("ieee_matpower/"+key+".m")
        rows.append(label("MATPOWER",key,v["num_nodes"],v["num_edges"],"case",p,
                          demands=v["num_scenarios"],edge_units="collapsed corridors"))
    p = ROOT/"outputs/phase3_tokyo_geographic/phase3b_tokyo_results.json"
    info = json.loads(p.read_bytes())["meta"]
    rows.append(label("Tokyo","Kanto",info["num_nodes"],info["num_edges"],"constructed",p,demands=630))
    rows.extend(water(k) for k in ["hanoi",*WDS_BLOBS])
    p = raw("microvascular/network.dat")
    v = label("Secomb","NetFlowV2",972,1130,"anatomy",p,edge_units="subsegments")
    assert v["file_sha256"]=="06adeaaee292204d4463d7eca4661b3e435925ecd848ee824440b0de31604459"
    rows.append(v)
    p = ROOT/"results/GENFP_THERMAL_DATA_2026-12-16_HERMES.csv"
    with p.open(encoding="utf-8-sig") as f:
        table = list(csv.DictReader(f))
    sensors = {r["sensor"] for r in table}
    cases = {r["condition_id"] for r in table}
    assert len({(r["sensor"],r["condition_id"]) for r in table})==len(table)==108
    assert (len(sensors),len(cases))==(18,6)
    rows.append(label("HERMES","demonstrator","","","sensor_only",p,
                      sensors=len(sensors),conditions=len(cases)))
    return rows


if __name__=="__main__":
    rows = build()
    with DEST.open("w",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for v in rows for k in v)),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("PASS",len(rows),[(r["name"],r["match"]) for r in rows if r["domain"]=="water"])

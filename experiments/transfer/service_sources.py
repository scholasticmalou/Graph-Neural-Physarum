"""Input-only development exports for U15-C2/C3/C4. No policy or label archive."""
from dataclasses import asdict, replace
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.transfer.lock_transfer import ROOT, LOCK, SPLIT, MODELS, digest, read, check_groups
from experiments.unification.inventory_networks import raw
from experiments.extensions.microvascular.microvascular_physics import parse_secomb_network_dat
from src import hanoi_hydraulics as hw
from src.box_softmax import box_softmax
from src.material_coordinates import MaterialCoordinates

# run_genfp.WDNS historical A1 boxes, not the reader's default diameter range.
CITIES = {"hanoi": (.3048,1.016), "pescara": (.1,.5), "zhijiang": (.15,1.016),
          "modena": (.1,.5), "balerma": (.1,.65)}


def water(name, check):
    g,meta = hw.load_epanet_wdn(name,dtype=torch.float64)
    check("water:"+name,Path(meta["path"]))
    assert g.demands.shape[1]==1
    chart = MaterialCoordinates(g.lengths,g.budget,g.edge_mask,hw.HANOI_COST_GAMMA,
                                *CITIES[name],coefficient=hw.HANOI_COST_COEFF)
    x = g.lengths / g.lengths.sum(1,True)
    chart.require_feasible(x)
    keys = ("num_nodes","num_edges","num_junctions","reservoir_heads_m","units","headloss",
            "p_min_m","total_demand_m3s","target_budget_usd")
    info = dict({k:meta[k] for k in keys},box=CITIES[name],uniform=float(chart.to_native(x)[0,0]))
    pack = dict(initial=x, inputs=dict(batch=asdict(replace(g,d_ref=None)),
        chart={k:v for k,v in vars(chart).items() if not k.startswith("_") and k not in ("lower","upper")}))
    return pack,info


def anatomy(check):
    path = raw("microvascular/network.dat")
    check("Secomb:NetFlowV2",path)
    g = parse_secomb_network_dat(path)
    chart = g.coordinates()
    before = chart.to_shares(g.d_init)
    x = box_softmax(before.masked_fill(~g.edge_mask,1.).log(),chart)
    aligned = replace(g,d_init=chart.to_native(x))
    x = chart.to_shares(aligned.d_init)
    x = x/x.sum(1,True)
    chart.require_feasible(x)
    info = dict(nodes=int(g.node_mask.sum()),edges=int(g.edge_mask.sum()),
                targets=int(g.capillary_mask.sum()),anchors=int(g.fixed_mask.sum()),
                below=int((g.d_init<g.d_min).sum()), moved=float(.5*(x-before).abs().sum()),
                volume=float(g.budget[0]),box=[g.d_min,g.d_max])
    assert tuple(info[k] for k in ("nodes","edges","targets","anchors","below"))==(972,1130,553,1,3)
    return dict(initial=x,inputs=dict(batch=asdict(aligned),occlusion=None)), info


def boundary(check):
    path = ROOT/"results/GENFP_THERMAL_DATA_2026-12-16_HERMES.csv"
    check("HERMES:demonstrator",path)
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    data = {(r["condition_id"],r["sensor"]):r for r in rows}
    assert len(data)==len(rows)==108
    inputs, audit = {}, {}
    for i in range(1,4):
        run = f"SP{i}"
        on,off = [[r for r in rows if r["condition_id"]==run+"_"+c] for c in ("1","0")]
        assert len(on)==len(off)==18
        def temps(block, role):
            return {r["sensor"]:float(r["T_K"]) for r in block if r["role"]==role}
        for block, power in ((on,3.48),(off,0.)):
            assert all(abs(sum(float(r[f"pch{n}_W"]) for n in (1,2,3))-power)<1.e-10 for r in block)
            assert [len(temps(block,k)) for k in ("interface","base","shield","payload")]==[1,2,4,11]
        inputs[run] = {k:float(np.mean(list(temps(on,k).values()))) for k in ("interface","base","shield")}
        def changes(role):
            a,b = temps(on,role),temps(off,role)
            return [a[k]-b[k] for k in a]
        audit[run] = dict(setpoint_K=float(on[0]["setpoint_K"]),**inputs[run],
                          interface_shift=changes("interface")[0],
                          payload_mean_shift=float(np.mean(changes("payload"))),
                          payload_max_shift=max(changes("payload")))
    return inputs, audit


def prepare(out):
    out.mkdir(exist_ok=False,parents=True)
    freeze = read(LOCK)
    assert digest(SPLIT)==freeze["split_sha256"] and not freeze["evaluation_enabled"] and not freeze["extensions_enabled"]
    assert digest(MODELS.parent/"GenFP-shared-v1.zip")==freeze["model_package"]
    with SPLIT.open(encoding="utf8") as f:
        records = list(csv.DictReader(f))
    check_groups(records)
    allowed = {r["id"]:r["sha256"] for r in records if r["partition"]=="development" and
               r["status"] in ("previous_policy_results","sensor_only")}
    used = {}
    def check(name,path):
        if name not in allowed or digest(path)!=allowed[name]:
            raise ValueError(f"Not an authorized development input: {name}")
        used[name] = allowed[name]
    city, info = {}, {}
    for name in CITIES:
        city[name],info[name] = water(name,check)
    micro,info["secomb"] = anatomy(check)
    heat,info["HERMES"] = boundary(check)
    assert len(used)==7
    files = {}
    for kind,d in (("water",city),("micro",{"secomb":micro}),("heat",heat)):
        path = out/f"{kind}.pt"
        torch.save(d,path)
        torch.load(path,map_location="cpu",weights_only=True)
        files[kind] = digest(path)
    meta = dict(info=info, sources=used, public=files, registry=digest(SPLIT), package=freeze["model_package"],
                models={k:m["sha256"] for k,m in freeze["models"].items()},script=digest(Path(__file__)))
    (out/"intake.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print(digest(out/"intake.json"),files)


if __name__=="__main__":
    prepare(Path(sys.argv[1]))

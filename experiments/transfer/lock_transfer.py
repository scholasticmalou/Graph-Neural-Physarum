"""Validate identities, source groups and access limits before any policy evaluation."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/"archive/genfp_transfer_prep_20261216"
MODELS = ROOT/"archive/genfp_release_20261216/models"
DATA = ROOT/"data"
LOCK = DATA/"GENFP_U14_FREEZE_2026-12-16.json"
SPLIT = DATA/"GENFP_U14_GROUPS_2026-12-16.csv"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def serial_chains(edges, boundary, target, failed):
    """Degree-two interiors carry one conserved flow, regardless of image subdivision."""
    tagged = set(boundary)
    incident = {}
    for i,(u,v) in enumerate(edges):
        if u==v:
            raise ValueError("Self loop")
        incident.setdefault(u,[]).append(i)
        incident.setdefault(v,[]).append(i)
    chains = nx.Graph()
    chains.add_nodes_from(range(len(edges)))
    for node,ids in incident.items():
        if node not in tagged and len(ids)==2:
            chains.add_edge(*ids)
    groups = list(nx.connected_components(chains))
    mask = [sorted(g) for g in groups if failed[list(g)].any()]
    return dict(chains=len(groups),target_chains=sum(int(target[list(g)].any()) for g in groups),
                failed_chains=len(mask),failed_rows_zero_based=mask)


def chain_report():
    with np.load(BASE/"sources/fadu_input.npz",allow_pickle=False) as source, \
         np.load(BASE/"fadu/original_only.npz",allow_pickle=False) as z:
        edges=source["edges"]
        target=z["targets"]
        np.testing.assert_array_equal(edges[:,3],z["source_flow"])
        np.testing.assert_array_equal(edges[:,4],z["hd"])
        np.testing.assert_array_equal((edges[:,2]<=10)&(abs(edges[:,3])>=.2),target)
        failed=(abs(z["q"])+1.e-6<.5*abs(edges[:,3]))&target
        cut=serial_chains(edges[:,:2].astype(int),source["boundary"][:,0].astype(int),target,failed)
        assert (cut["chains"],cut["target_chains"],cut["failed_chains"])==(295,112,2)
        assert int(failed.sum())==5
        return dict(**cut,eligible_segments=int(target.sum()),deficit_segments=int(failed.sum()),
                    targets_zero_hd=int((target&(edges[:,4]==0)).sum()))


def check_groups(rows):
    split,hashes,identities={},{},set()
    for row in rows:
        k=row["cluster"]
        s=row["partition"]
        h=row["sha256"]
        if row["id"] in identities or not k or len(h)!=64:
            raise ValueError("Invalid source identifier")
        if split.setdefault(k,s)!=s or hashes.setdefault(h,k)!=k:
            raise ValueError("Source leakage between partitions or clusters")
        if row["score_access"]!="locked":
            raise ValueError("U14 grants no model access")
        identities.add(row["id"])
    return dict(records=len(rows),group_counts=dict(Counter(split.values())))


def build():
    assert __debug__
    release=MODELS.parent/"GenFP-shared-v1.zip"
    assert digest(release)=="e1127474d7650fb0835eec5af6f6aa2fc449a502c4fe51021e96045a8c9bb0b8"
    models=read(MODELS/"manifest.json")["models"]
    assert {m["seed"] for m in models.values()}=={0,1} and len(models)==2
    for key,v in models.items():
        assert v["sha256"]==digest(MODELS/key) and v["parameters"]==25800
    intake=read(BASE/"intake.json")
    new_sources=read(BASE/"sources.json")
    for key,v in new_sources.items():
        name="case1888rte.m" if key=="grid" else key+".zip"
        assert digest(BASE/"sources"/name)==v["sha256"]
    for key,v in intake["derived"].items():
        assert digest(BASE/"sources"/key)==v
    kl=read(BASE/"kl/report.json")
    fadu=read(BASE/"fadu/report.json")
    assert kl["pass"] and kl["physical"]==digest(BASE/"kl/physical.npz")
    assert fadu["numerics_pass"] and fadu["raw"]==digest(BASE/"fadu/original_only.npz")
    assert fadu["inputs"]==intake["derived"]["fadu_input.npz"]
    assert fadu["physics"]==digest(ROOT/"experiments/extensions/microvascular/microvascular_physics.py")
    for report,fn in [(kl,"kl_native.py"),(fadu,"fadu_native.py")]:
        assert report["script"]==digest(Path(__file__).with_name(fn))
    rows=[]
    def add(key,domain,cluster,partition,stage,h):
        rows.append(dict(id=key,domain=domain,cluster=cluster,partition=partition,
                         status=stage,score_access="locked",sha256=h))

    old=DATA/"GENFP_SOURCE_INVENTORY_2026-12-16.csv"
    with old.open(encoding="utf8") as f:
        for item in csv.DictReader(f):
            family,key,h=item["domain"],item["name"],item["file_sha256"]
            r=family+":"+key
            cluster=family+":"+(item["shape"] or key)
            if key=="kl":
                assert h==kl["source"]==digest(ROOT/"archive/raw_data/epanet_wdn/kl.inp")
                add(r,"water",cluster,"candidate","native_checked",h)
            elif item["role"]=="unused":
                add(r,"water",cluster,"quarantine","unsupported_device",h)
            elif family=="HERMES":
                add(r,"thermal",cluster,"development","sensor_only",h)
            elif family=="Secomb":
                add(r,"micro",cluster,"development","previous_policy_results",h)
            elif family=="water":
                add(r,"water",cluster,"development","previous_policy_results",h)
            else:
                add(r,"linear",cluster,"development","historical_multiload",h)

    add("case1888rte","linear","RTE:FR","quarantine","branch_model_mismatch",new_sources["grid"]["sha256"])
    for v in intake["micro"]:
        key=v["repo"]+":"+v["file"]
        if v["cluster"]=="fadu":
            assert v["types"]=={"0":1,"2":73} and v["boundary_count_ok"] and not v["missing_terminals"]
            add(key,"micro","micro:fadu","candidate","native_checked_source_semantics_pending",v["sha256"])
        else:
            status=dict(ld93="header_disagrees",r3230="no_anchor",brain49="relative_flows",
                        coronary="incomplete_boundary",brain_610="inferred_or_unknown_boundary")[v["cluster"]]
            add(key,"micro","micro:"+v["cluster"],"quarantine",status,v["sha256"])
    for v in intake["thermal"]:
        add("AcubeSAT:"+v["file"],"thermal","AcubeSAT","quarantine","incomplete_thermal_assembly",v["sha256"])
    summary=check_groups(rows)
    assert summary["group_counts"]["candidate"]==2
    assert len({r["cluster"] for r in rows if r["id"].startswith("SNDlib:")})==25
    return rows,dict(version="U14.1",model_package=digest(release),models=models,groups=summary,
         evaluation_enabled=False,extensions_enabled=False,order=["four_domain_comparisons","N-1","multi-demand"],
         inputs={p.name:digest(p) for p in (old,BASE/"intake.json",BASE/"sources.json",
             BASE/"kl/report.json",BASE/"fadu/report.json",
             ROOT/"experiments/protocols/GENFP_U14_TRANSFER_2026-12-16.md",
             ROOT/"experiments/protocols/GENFP_U14_FADU_2026-12-16.md")},
         fadu=chain_report())


def main():
    rows,doc=build()
    if "--create" in sys.argv:
        if LOCK.exists() or SPLIT.exists():
            raise FileExistsError("Never replace the signed U14 split")
        with SPLIT.open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        LOCK.write_text(json.dumps(dict(**doc,split_sha256=digest(SPLIT)),indent=2)+"\n",encoding="utf8")
    with SPLIT.open(encoding="utf8") as f:
        assert list(csv.DictReader(f))==rows
    assert read(LOCK)==dict(**doc,split_sha256=digest(SPLIT))
    print("PASS",doc["groups"],doc["fadu"],digest(LOCK))


if __name__=="__main__":
    main()

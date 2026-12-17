"""W1-Broad: fixed-budget coverage substitution and frozen three-panel evaluation."""

import argparse
from collections import Counter
from dataclasses import replace
import math
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from run_genfp_water_w1_independent import HASHES, effect, read, topology_keys
from run_genfp_water_w1_stress import boundary, geometry, model_paths, pressure, summary, unit
from run_neural_physarum_v2 import _write_json
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file, sha256_tensors
from src.genfp_water_load_observation import WaterLoadMean
from src.hanoi_hydraulics import WaterNetworkBatch
from src.physical_observables import prepare_topology
from summarize_genfp_boundary_heads import compare, directions
from train_genfp_boundary_exposure import PANEL_HASH, train
from train_genfp_boundary_heads import assess, load_panels
from water_boundary_head_pair import ADAPTER


STRESS_HASH = "11c145ebc3eb9f43a5f5d4e72adf67a845c5b70d18155f4e57e81037582d788f"
INDEPENDENT_HASH = "745bcfcce7f2cec88b86f16755bb975a9bd0e5a05832f3aebef86c28bcf4caa7"
TIERS = ((2,0,30),(2,0,60),(2,15,30),(2,15,60),(3,0,30),(3,0,60),(3,15,30),(3,15,60))
DEFICITS = (1.0,1.25,1.5,1.75,2.,2.25,2.5,2.75,3.,3.25,3.75,4.)


def install_rows(original, sub, indices):
    keys = ("demands","res_mask","res_heads_node","h_min","non_bridge_mask")
    return replace(original,**{k:getattr(original,k).index_copy(0,indices,getattr(sub,k)) for k in keys})


def alter(eq, n_source, width, gap):
    fixed = eq.effective_res_mask().clone()
    if not (fixed.sum(-1)==2).all() or (eq.h_min_node is not None or eq.elevations is not None):
        raise ValueError("Expected W1 synthetic two-source geometry")
    r0 = eq.res_idx
    r1 = (fixed & ~torch.nn.functional.one_hot(r0,eq.num_nodes).bool()).long().argmax(-1)
    ii = torch.arange(eq.batch_size)
    demands = eq.demands
    if n_source == 3:
        delta0 = (eq.coords-eq.coords[ii,r0,None]).square().sum(-1)
        delta1 = (eq.coords-eq.coords[ii,r1,None]).square().sum(-1)
        r2 = torch.minimum(delta0,delta1).masked_fill(~eq.node_mask | fixed,-torch.inf).argmax(-1)
        fixed[ii,r2] = True
        demand = demands.masked_fill(fixed[:,None],0.)
        old_sum, new_sum = demands.sum(-1,keepdim=True), demand.sum(-1,keepdim=True)
        if (new_sum<=0.).any():
            raise ValueError("No consumer to receive preserved load")
        demands = demand*old_sum/new_sum
        torch.testing.assert_close(demands.sum(-1,keepdim=True),old_sum,atol=1e-14,rtol=1e-14)
    heads = torch.where(fixed,eq.res_head[:,None],0.)
    heads[ii,r0] -= width/2.
    heads[ii,r1] += width/2.
    torch.testing.assert_close(heads.sum(-1)/fixed.sum(-1),eq.res_head,atol=1e-12,rtol=0)
    g = replace(eq,demands=demands,res_mask=fixed,res_heads_node=heads)
    g = replace(g,non_bridge_mask=prepare_topology(g).admissible_closure)
    lowest = pressure(g)
    out = replace(g,h_min=lowest-gap)
    torch.testing.assert_close(pressure(out)-out.h_min,gap,atol=1e-10,rtol=0)
    return out


@torch.no_grad()
def prepare(a):
    if (sha256_file(a.panels)!=PANEL_HASH or sha256_file(a.stress)!=STRESS_HASH
            or sha256_file(a.independent)!=INDEPENDENT_HASH):
        raise ValueError("An evaluation or training panel differs from its archive")
    data, _, _, _ = load_panels(a.panels,"cpu")
    independent, _, _, _ = load_panels(a.independent,"cpu")
    stress = torch.load(a.stress,map_location="cpu",weights_only=True)
    eq, alt = data["train"]
    used = set(topology_keys(eq))
    disallowed = {x for v in stress.values() for x in v["topology"]}
    disallowed |= {x for g,_ in independent.values() for x in topology_keys(g)}
    if used & disallowed:
        raise ValueError("Evaluation topology overlaps original training")
    used |= disallowed
    used |= {x for g,_ in data.values() for x in topology_keys(g)}
    rng = np.random.default_rng(93241)
    picked = rng.permutation(64)[:32].reshape(8,4)
    allocation = []
    lower_groups = 0
    for i, (_,_,h) in enumerate(TIERS):
        if h==60:
            allocation += [(i,1,0),(i,1,1)]
        else:
            allocation += [(i,lower_groups%2,0)]
            lower_groups += 1
    if len(allocation)!=len(DEFICITS) or sum(h==0 for _,h,_ in allocation)!=2:
        raise ValueError("Unexpected pressure stress count")
    doses = dict(zip(allocation, rng.permutation(DEFICITS), strict=True))
    original = (eq,alt)
    new = [eq,alt]
    changes = []
    for j,(n,l,h) in enumerate(TIERS):
        ids = torch.as_tensor(picked[j])
        graphs = []
        for k,s in enumerate((l,h)):
            g = [float(-doses[j,k,i]) if (j,k,i) in doses else 5. for i in range(len(ids))]
            v = alter(eq.slice(ids),n,s,eq.h_min.new_tensor(g))
            new[k] = install_rows(new[k],v,ids)
            graphs.append(v)
            changes.append({"slot":k,"sources":n,"span":s,"ids":ids.tolist(),"pressure_margin_m":g})
        torch.testing.assert_close(graphs[0].demands,graphs[1].demands,rtol=0,atol=0)
    n_bad = int(sum((pressure(g)<g.h_min).sum() for g in new))
    if n_bad!=12:
        raise ValueError(f"Expected 12 initial pressure violations, got {n_bad}")
    keep = sorted(set(range(64))-set(picked.ravel().tolist()))
    for g,g0 in zip(new,original,strict=True):
        if list(topology_keys(g0))!=list(topology_keys(g)):
            raise ValueError("Training changed geometry")
        if batch_fingerprint(g.slice(keep))!=batch_fingerprint(g0.slice(keep)):
            raise ValueError("Unmodified anchors changed")
        x = ADAPTER.coordinates(g)
        y = ADAPTER.coordinates(g0)
        torch.testing.assert_close(x.lower,y.lower,atol=0,rtol=0)
        torch.testing.assert_close(x.upper,y.upper,atol=0,rtol=0)
    extra = {}
    for n in (22,42):
        eq, three, source = geometry(n,count=6,seed=96600+n)
        ids = list(topology_keys(eq))
        if used.intersection(ids) or len(set(ids))!=len(ids):
            raise ValueError("New triple-source graph already seen")
        used.update(ids)
        ref = boundary(eq,three,source,2,30)
        g = replace(boundary(eq,three,source,3,60),h_min=pressure(ref)-5.)
        extra[f"X{n}_3_60"] = {"graph":vars(g),"hash":batch_fingerprint(g),"topology":ids,
                                "spec":{"block":"independent_three","n":n,"sources":3,"span":60},
                                "initial_margin_m":(pressure(g)-g.h_min).tolist()}
    torch.save(tuple(vars(g) for g in new), a.out/"broad_train.pt")
    torch.save(extra,a.out/"fresh_three.pt")
    _write_json(a.out/"coverage.json",{"changed":changes,"unchanged":keep,"initial_deficit_instances":n_bad,
                                     "original_graphs":list(topology_keys(original[0])),
                                     "train_sha256":sha256_file(a.out/"broad_train.pt"),
                                     "fresh_sha256":sha256_file(a.out/"fresh_three.pt")})
    print("Frozen: 32 anchors, 32 substituted pairs with 12 deficits, 12 independent three-source tests",flush=True)


def fit(a):
    original = read(a.weights/f"probe{a.seed}"/"run.json")
    panel = a.root/"broad_train.pt"
    cov = read(a.root/"coverage.json")
    if sha256_file(panel)!=cov["train_sha256"] or a.seed not in (0,1):
        raise ValueError("Unknown training allocation")
    enable_strict_determinism(3+a.seed*100)
    m = WaterLoadMean(enabled=True).double()
    if sha256_tensors(m.state_dict())!=original["initial_sha256"]:
        raise ValueError("W1-Broad initialization does not match the original W1 arm")
    graphs = tuple(WaterNetworkBatch(**g) for g in torch.load(panel,map_location="cpu",weights_only=True))
    a.arm, a.device = "D_match","cpu"
    train(a, model_factory=lambda:WaterLoadMean(enabled=True),training_pair=graphs)
    rr = read(a.out/"run.json")
    for key in ("initial_sha256","order","params","panel_sha256","device"):
        if rr[key] != original[key]:
            raise ValueError(f"Unmatched coverage comparator {key}")
    for p,q in zip(rr["history"],original["history"],strict=True):
        if any(p[k]!=q[k] for k in ("epoch","exposure","pure_eq_updates","updates")):
            raise ValueError("The only changing variable must be training exposure content")
    _write_json(a.out/"broad.json",{"seed":a.seed,"train_sha256":cov["train_sha256"],
                "checkpoint_sha256":sha256_file(a.out/"e24.pt"),"run_sha256":sha256_file(a.out/"run.json")})


def load_model(a,kind):
    if kind=="old":
        root = a.weights/f"probe{a.seed}"
        digest = HASHES["probe"][a.seed]
    elif kind=="broad":
        root = a.root/f"broad{a.seed}"
        d = read(root/"broad.json")
        if d["run_sha256"]!=sha256_file(root/"run.json") or d["train_sha256"]!=read(a.root/"coverage.json")["train_sha256"]:
            raise ValueError("W1-Broad manifest does not match the main training run")
        digest = d["checkpoint_sha256"]
    else:
        raise ValueError(kind)
    if sha256_file(root/"e24.pt")!=digest:
        raise ValueError("Changed checkpoint")
    m = WaterLoadMean(enabled=True).double().eval()
    m.load_state_dict(torch.load(root/"e24.pt",map_location="cpu",weights_only=True),strict=True)
    return m


@torch.no_grad()
def eval_witness(a):
    if sha256_file(a.independent)!=INDEPENDENT_HASH:
        raise ValueError("Independent panel differs from the frozen N22/N42 reference")
    ds, ws, _, _ = load_panels(a.independent,"cpu")
    m = load_model(a,"broad")
    out = {k:assess(m,*ds[k],ws[k]) for k in ("id","ood")}
    _write_json(a.out,out)


def eval_stress(a):
    src = a.stress if a.family=="old_stress" else a.root/"fresh_three.pt"
    digest = STRESS_HASH if a.family=="old_stress" else read(a.root/"coverage.json")["fresh_sha256"]
    if sha256_file(src)!=digest:
        raise ValueError("Unexpected frozen stress panel")
    m = None if a.variant=="unit" else load_model(a,a.variant)
    if m is None and a.family!="fresh_three":
        raise ValueError("Reuse previously scored Unit on the original pressure screen")
    out = {}
    for k,d in torch.load(src,map_location="cpu",weights_only=True).items():
        if d["spec"]["n"]!=a.n:
            continue
        g = WaterNetworkBatch(**d["graph"])
        if batch_fingerprint(g)!=d["hash"]:
            raise ValueError("Stress group changed after data freeze")
        if m is None:
            cases = [unit(g.slice(slice(i,i+1)),d["spec"]["span"]) for i in range(g.batch_size)]
        else:
            cases = model_paths(g,m)
        for c,gap in zip(cases,d["initial_margin_m"],strict=True):
            if not math.isclose(c["path"][0]["nom_max_deficit"],max(-gap,0.),rel_tol=1e-8,abs_tol=1e-9):
                raise ValueError("Different starting material or pressure rule")
            c["start_margin_m"] = gap
        out[k] = {"spec":d["spec"],"topologies":d["topology"],"rows":cases}
    _write_json(a.out,{"groups":out,"panel":digest,"seed":a.seed,"n":a.n,"variant":a.variant})


def join_stress(docs):
    out = {}
    for name,p in docs:
        for k,v in p["groups"].items():
            g = out.setdefault(k,{"spec":v["spec"],"topologies":v["topologies"],"arms":{}})
            if g["spec"]!=v["spec"] or g["topologies"]!=v["topologies"]:
                raise ValueError("Distinct stress groups were not aligned")
            g["arms"].setdefault(name,[]).extend(v["rows"])
    return out


def stress_table(cases):
    out = {}
    for k,c in cases.items():
        r = c["arms"]
        n = len(c["topologies"])
        if len(r["unit"])!=n or any(len(r[a])!=2*n for a in ("old","broad")):
            raise ValueError("Missing stress runs")
        comp = {}
        for name in ("old","unit"):
            z = r[name]*(2 if name=="unit" else 1)
            pairs = [(a["path"][-1]["total"],b["path"][-1]["total"])
                     for a,b in zip(r["broad"],z,strict=True) if a["terminal_ok"] and b["terminal_ok"]]
            comp[name] = {"common":len(pairs), "delta_pct":100*math.expm1(fmean(math.log(a/b) for a,b in pairs))
                         if pairs else None}
        old_unit = [(a["path"][-1]["total"],b["path"][-1]["total"])
                    for a,b in zip(r["old"],r["unit"]*2,strict=True) if a["terminal_ok"] and b["terminal_ok"]]
        out[k] = {"spec":c["spec"],"arms":{a:summary(v) for a,v in r.items()},"delta":comp,
                  "old_vs_unit":100*math.expm1(fmean(math.log(a/b) for a,b in old_unit)) if old_unit else None}
    return out


def aggregate(a):
    root = a.root
    old_docs, new_docs = [],[]
    for n in (22,42,80):
        old_docs.append(("unit",read(a.old_stress_dir/f"unit0_{n}.json")))
        for s in (0,1):
            old_docs.append(("old",read(a.old_stress_dir/f"probe{s}_{n}.json")))
            old_docs.append(("broad",read(root/f"stress_broad{s}_{n}.json")))
            if n!=80:
                for k in ("old","broad"):
                    new_docs.append((k,read(root/f"fresh_{k}{s}_{n}.json")))
        if n!=80:
            new_docs.append(("unit",read(root/f"fresh_unit0_{n}.json")))
    old, fresh = join_stress(old_docs),join_stress(new_docs)
    if len(old)!=28 or len(fresh)!=2:
        raise ValueError("Incomplete evaluation panels")
    idb = {}
    for sp in ("id","ood"):
        rows = []
        for s in (0,1):
            ob = read(a.independent_dir/f"new_probe{s}.json")["panels"][sp]["rows"]
            nb = read(root/f"broad_ind{s}.json")[sp]["rows"]
            rows.append((ob,nb))
        o = rows[0][0]+rows[1][0]
        b = rows[0][1]+rows[1][1]
        refs = read(a.independent_dir/f"new_{sp}_budget.json")["rows"]["unit"]
        idb[sp] = {"old":directions(o),"broad":directions(b),
                   "pair":[compare(o,b,h) for h in (0,1)],
                   "old_vs_unit":[effect(o,refs[h],h,"last") for h in (0,1)],
                   "broad_vs_unit":[effect(b,refs[h],h,"last") for h in (0,1)]}
    z = old["B22_2_60"]
    ix = [i for i,r in enumerate(z["arms"]["unit"]) if abs(r["start_margin_m"]+3.61)<.01]
    if len(ix)!=1:
        raise ValueError("Historical deep deficit graph was not uniquely matched")
    j = ix[0]
    deep = {a:[{"initial_deficit_m":r["path"][0]["nom_max_deficit"],"terminal":r["terminal_ok"],
                "terminal_deficit_m":r["path"][-1]["nom_max_deficit"],"recovery_step":r["recovery"]}
               for i,r in enumerate(z["arms"][a]) if i%len(z["topologies"])==j]
            for a in ("old","broad","unit")}
    _write_json(a.out,{"independent":idb,"stress":stress_table(old),"fresh_three":stress_table(fresh),
                      "deep":deep,"coverage":read(root/"coverage.json")})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","train","witness","stress","aggregate"))
    for key in ("panels","independent","stress","weights","out","root","old-stress-dir","independent-dir"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--seed",type=int,choices=(0,1),default=0)
    p.add_argument("--n",type=int,choices=(22,42,80))
    p.add_argument("--family",choices=("old_stress","fresh_three"))
    p.add_argument("--variant",choices=("old","broad","unit"))
    a = p.parse_args()
    torch.set_num_threads(1)
    enable_strict_determinism(11)
    {"prepare":prepare,"train":fit,"witness":eval_witness,"stress":eval_stress,"aggregate":aggregate}[a.mode](a)


if __name__=="__main__":
    main()

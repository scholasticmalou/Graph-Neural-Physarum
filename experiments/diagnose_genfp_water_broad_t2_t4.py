"""Frozen direction/amount counterfactuals and snapshot gradient accounting."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from benchmark_np_water_anchors import ANCHORS, anchor_loss, water_score
from diagnose_np_water_equal_tv import align
from run_genfp_water_w1_broad import load_model
from run_genfp_water_w1_independent import read
from run_neural_physarum_v2 import BATCH_SIZE, GRAD_CLIP, _write_json
from src.box_softmax import box_softmax
from src.determinism import batch_fingerprint, enable_strict_determinism, sha256_file, sha256_tensors
from src.genfp_water_load_observation import WaterLoadMean
from src.hanoi_hydraulics import WaterNetworkBatch
from src.neural_physarum_v2 import rollout
from src.physical_observables import hydraulic_batch, observe
from train_genfp_boundary_heads import SERVICE_TOL_M, WaterCase
from water_boundary_head_pair import ADAPTER


KEYS = ("total","nom_diss_kw","nom_max_deficit")
MODES = ("old","broad")
STRESS_HASH = "11c145ebc3eb9f43a5f5d4e72adf67a845c5b70d18155f4e57e81037582d788f"


def pack(score, i):
    return {k:float(score[k][i]) for k in KEYS}


@torch.no_grad()
def state_probes(g, models, name, seed, topologies):
    c = WaterCase(g)
    chart, topo = c.chart, c.topology
    policies = {k:m.bind_graph(g,topo) for k,m in models.items()}
    paths = {k:rollout(p,chart,g,steps=4,topology=topo) for k,p in policies.items()}
    runtime = hydraulic_batch(g,topo)
    rows = []
    for owner,t in paths.items():
        memory = {k:None for k in MODES}
        for i,x in enumerate(t.shares[:-1]):
            obs = observe(x,chart,runtime,topo,perturb=True,encoding="bounded",pressure="tangent",
                          keep_hydraulic_pair=True)
            actions, destination = {},{}
            for k,p in policies.items():
                actions[k],memory[k] = p(obs,topo,memory[k],chart,x,t.shares[0])
                destination[k] = box_softmax(torch.where(g.edge_mask,x,1.).log()+actions[k],chart)
            torch.testing.assert_close(actions[owner],t.actions[i],atol=0,rtol=0)
            torch.testing.assert_close(destination[owner],t.shares[i+1],atol=0,rtol=0)
            if not i:
                continue
            (a,b),ma,mb,target = align(x,destination["old"],destination["broad"])
            for z in (a,b):
                chart.require_feasible(z,atol=1e-12)
                torch.testing.assert_close(.5*(z-x).abs().sum(-1,keepdim=True),target,rtol=1e-10,atol=1e-12)
            start = c.score(x)
            full = {k:c.score(y) for k,y in destination.items()}
            equal = {"old":c.score(a),"broad":c.score(b)}
            aa,bb = destination["old"]-x,destination["broad"]-x
            cos = torch.nn.functional.cosine_similarity(aa,bb,dim=-1,eps=1e-15)
            for j,topology in enumerate(topologies):
                rows.append({"cell":name,"topology":topology,"seed":seed,"owner":owner,"step":i+1,
                             "start":pack(start,j),"moves":{"old":float(ma[j]),"broad":float(mb[j]),
                                                            "equal":float(target[j])},
                             "direction_cosine":float(cos[j]),
                             "full":{k:pack(v,j) for k,v in full.items()},
                             "equal":{k:pack(v,j) for k,v in equal.items()}})
    return rows


def direction(args):
    if sha256_file(args.stress)!=STRESS_HASH:
        raise ValueError("Expected frozen stress panel")
    fresh = args.root/"fresh_three.pt"
    if sha256_file(fresh)!=read(args.root/"coverage.json")["fresh_sha256"]:
        raise ValueError("Expected frozen new three-source panel")
    tables = [torch.load(p,map_location="cpu",weights_only=True) for p in (args.stress,fresh)]
    models = {k:load_model(args,k) for k in MODES}
    rows = []
    for n in (22,42):
        for d,name in zip(tables,(f"B{n}_3_60",f"X{n}_3_60"),strict=True):
            c = d[name]
            g = WaterNetworkBatch(**c["graph"])
            if batch_fingerprint(g)!=c["hash"]:
                raise ValueError("Stress sample was modified")
            rows += state_probes(g,models,name,args.seed,c["topology"])
    if len(rows)!=28*2*3:
        raise ValueError("Incomplete direction panel")
    _write_json(args.out,{"seed":args.seed,"rows":rows})


def vjp(obj, params):
    values = torch.autograd.grad(obj,params,allow_unused=True,retain_graph=True)
    return torch.cat([(v.detach() if v is not None else torch.zeros_like(p)).flatten()
                      for v,p in zip(values,params,strict=True)])


def cosine(a,b):
    d = a.norm()*b.norm()
    return float((a@b)/d) if d>1e-30 else None


def gradient_parts(g, model, bad, first):
    c = WaterCase(g)
    path = c.trace(model).shares
    values = [c.score(path[t]) for t in (0,1,*ANCHORS)]
    measured_bad = values[0]["nom_max_deficit"] > SERVICE_TOL_M
    torch.testing.assert_close(measured_bad,bad)
    w = ADAPTER.nom_head_weight
    D = torch.stack([x["nom_diss_kw"] for x in values[2:]])
    P = w*torch.stack([x["nom_head_pen"] for x in values[2:]])
    total = torch.stack([x["total"] for x in values[2:]])
    torch.testing.assert_close(D+P,total,atol=1e-10,rtol=1e-12)
    weights = total.new_tensor([.8**(15-t) for t in ANCHORS])
    weight = weights[:,None]/(weights.sum()*g.batch_size*total.detach())
    ps = tuple(model.parameters())
    terms = {}
    for tag, m in (("bad",bad),("other",~bad)):
        for key,val in (("diss",D),("pressure",P)):
            terms[f"{tag}_{key}"] = vjp((val[:,m]*weight[:,m]).sum(),ps)
    total_grad = sum(terms.values())
    if first:
        old = anchor_loss(total / values[0]["total"].detach())
        torch.testing.assert_close(total_grad,vjp(old,ps),atol=1e-10,rtol=1e-8)
    r = g.effective_res_mask()
    heads = g.effective_res_heads()
    span = heads.masked_fill(~r,-torch.inf).amax(-1)-heads.masked_fill(~r,torch.inf).amin(-1)
    triple_wide = (r.sum(-1)==3) & (span>=60.-1e-10)
    terms["late_diss"] = vjp((D[1:]*weight[1:]).sum(),ps)
    terms["late_triple_wide_diss"] = vjp((D[1:,triple_wide]*weight[1:,triple_wide]).sum(),ps)
    scale = min(1., GRAD_CLIP/(float(total_grad.norm())+1e-6))
    res = {"bad":int(bad.sum()),"wide_triple":int(triple_wide.sum()),"clip_factor":scale,
           "norms":{k:float(v.norm()) for k,v in {**terms,"bad_total":terms["bad_diss"]+terms["bad_pressure"],
                     "other_total":terms["other_diss"]+terms["other_pressure"],"joint":total_grad}.items()},
           "pressure_vs_late_diss":cosine(terms["bad_pressure"],terms["late_diss"]),
           "pressure_vs_wide_late_diss":cosine(terms["bad_pressure"],terms["late_triple_wide_diss"]),
           "bad_still_unserved":[int(((v["nom_max_deficit"]>SERVICE_TOL_M)&bad).sum()) for v in values]}
    return res,{k:v*scale for k,v in terms.items()}


def gradient(args):
    root = args.root
    cov = read(root/"coverage.json")
    train_file = root/"broad_train.pt"
    if sha256_file(train_file)!=cov["train_sha256"]:
        raise ValueError("Changed training exposures")
    train = tuple(WaterNetworkBatch(**g) for g in torch.load(train_file,map_location="cpu",weights_only=True))
    folder = root/f"broad{args.seed}"
    manifest = read(folder/"broad.json")
    if manifest["run_sha256"]!=sha256_file(folder/"run.json") or manifest["train_sha256"]!=cov["train_sha256"]:
        raise ValueError("Broad snapshot doesn't belong to this treatment")
    metadata = read(folder/"run.json")
    enable_strict_determinism(3+args.seed*100)
    model = WaterLoadMean(enabled=True).double().eval()
    if sha256_tensors(model.state_dict())!=metadata["initial_sha256"]:
        raise ValueError("Incorrect original initialization")
    if args.epoch:
        f = folder/f"e{args.epoch}.pt"
        if sha256_file(f)!=metadata["checkpoints"][str(args.epoch)]["sha256"]:
            raise ValueError("Frozen diagnostic snapshot changed")
        model.load_state_dict(torch.load(f,map_location="cpu",weights_only=True),strict=True)
    before = sha256_tensors(model.state_dict())
    flags = torch.zeros((2,64),dtype=torch.bool)
    for q in cov["changed"]:
        for i,m in zip(q["ids"],q["pressure_margin_m"],strict=True):
            flags[q["slot"],i] = m < 0.
    if flags.sum().item()!=12:
        raise ValueError("Expected the twelve assigned initial pressure deficits")
    which_order = max(1,args.epoch)
    batches, totals = [], {}
    for ids in torch.tensor(metadata["order"][which_order-1]).split(BATCH_SIZE):
        for h,g in enumerate(train):
            b, terms = gradient_parts(g.slice(ids),model,flags[h,ids],not batches)
            b["slot"],b["ids"] = h,ids.tolist()
            batches.append(b)
            for key,val in terms.items():
                totals[key] = totals.get(key,0.)+val
    after = sha256_tensors(model.state_dict())
    if before!=after or sum(b["bad"] for b in batches)!=12:
        raise ValueError("Snapshot was updated or pressure strata were lost")
    strengths = {k:sum(b["norms"][k] for b in batches) for k in batches[0]["norms"]}
    clipped = {k:sum(b["norms"][k]*b["clip_factor"] for b in batches) for k in strengths}
    vals = {"seed":args.seed,"epoch":args.epoch,"batch_order_epoch":which_order,
            "snapshot_sha256":before,"norm_sums":strengths,"clipped_norm_sums":clipped,
            "bad_still_unserved":[sum(b["bad_still_unserved"][i] for b in batches) for i in range(5)],
            "pooled_clipped_pressure_vs_late":cosine(totals["bad_pressure"],totals["late_diss"]),
            "pooled_clipped_pressure_vs_triple_late":cosine(totals["bad_pressure"],totals["late_triple_wide_diss"]),
            "bad_pressure_signed_projection_on_late":float((totals["bad_pressure"]@totals["late_diss"])
                                                     /totals["late_diss"].square().sum()),"batches":batches}
    _write_json(args.out,vals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("direction","gradient"))
    for name in ("root","weights","stress","out"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--seed",type=int,choices=(0,1),required=True)
    p.add_argument("--epoch",type=int,choices=(0,12,24),default=0)
    a = p.parse_args()
    torch.set_num_threads(1)
    enable_strict_determinism(11)
    {"direction":direction,"gradient":gradient}[a.mode](a)

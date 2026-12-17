"""P2-G: synthetic-only sealed trajectories and same-state gate interventions."""
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import torch
from torch.nn.functional import cosine_similarity

from p2_gate_fit import ROOT,PREV,base,old,MATCH,SEEDS,verified,load,sha,state,read,save,meter,solve,project
import p2_assess as frozen
from p2_certify import validate

DIR=ROOT/"scores"


def tv(z):
    return z.abs().sum(-1)*.5


def action(shared,raw,gate,mask):
    return (3*(shared+gate*raw).tanh()).masked_fill(~mask,0.)


def alternatives(graph,occ,p,records):
    w,v,g=[torch.stack(values) for values in zip(*records,strict=True)]
    assert ((g>0)&(g<1)).all()
    co=graph.coordinates()
    valid=graph.edge_mask
    mean=g.masked_fill(~valid,0.).sum(2,keepdim=True)/valid.sum(1,keepdim=True)
    acts=[action(w,v,t,valid) for t in (g,mean,0.)]
    x=p["x"]
    data=dict(shared=w,raw=v,gate=g,valid=valid,qmin=graph.q_min_capillary)
    err=0.
    with meter() as costs:
        for label,a in zip(("native","mean","off"),acts,strict=True):
            y=torch.stack([project(x[t],a[t],co) for t in range(15)])
            if label=="native":
                err=(y-x[1:]).abs().max().item()
                assert err<1.e-12
                continue
            info=[]
            for t in range(15):
                co.require_feasible(y[t])
                sol=solve(graph,co,y[t],occ)
                info.append((sol["dissipation"]*base.physics.POWER_NW_PER_NL_MMHG_MIN,
                             sol["max_cap_deficit"]))
            power,gap=[torch.stack(values) for values in zip(*info,strict=True)]
            block=dict(power=power,gap=gap,move=tv(y-x[:-1]),tv=tv(y-x[1:]),
                       cos=cosine_similarity(y-x[:-1],x[1:]-x[:-1],dim=2,eps=1.e-15))
            data.update({label+"_"+k:r for k,r in block.items()})
    assert costs["calls"]==30 and costs["systems"]==graph.batch_size*30
    assert all(torch.isfinite(r).all() for r in data.values())
    return data,dict(check=err,calls=costs)


def cross(graphs,data):
    with meter() as costs:
        for side,opposite in (("D","N"),("N","D")):
            g=graphs[opposite]
            out=solve(g,g.coordinates(),data[side+"_x"][1])
            p,_=base.metric(out,g)
            data[side+"_cross_power"]=p
            data[side+"_cross_gap"]=out["max_cap_deficit"]
            ratio=p*data[side+"_power"][1]/data["D_power"][0].square()
            assert ratio.min()>=1.-1.e-8
    return costs


@torch.no_grad()
def panel(job):
    split,label,s=job
    graphs,occ,keys=groups[split]
    m=models[label,s]
    info=dict(signature=stamp,split=split,label=label,seed=s,keys=keys,state=state(m.state_dict()))
    out=DIR/f"{split}_{label}{s}.npz"
    if not out.exists():
        data={}
        for side,g in graphs.items():
            records=[]
            r=m.core.readout
            r.capture=lambda w,v,gate:records.append((w[...,0].clone(),v[...,0].clone(),gate[...,0].clone()))
            try:
                packet,info[side]=frozen.evaluate(m,g,occ,side)
            finally:
                r.capture=None
            # The N-anchor invariance check has three extra readouts, not executed steps.
            assert len(records)==(18 if side=="N" else 15)
            tic=perf_counter()
            more,info[side]["audit"]=alternatives(g,occ,packet,records[:15])
            info[side]["audit"]["seconds"]=perf_counter()-tic
            data.update({side+"_"+k:v for k,v in {**packet,**more}.items()})
        if occ is None:
            info["cross"]=cross(graphs,data)
        assert state(m.state_dict())==info["state"]
        frozen.write_packet(out,data,info)
    name=f"{split}_{MATCH[label]}{s}.npz"
    prior=PREV/"scores"/name
    assert sha(prior)==history["files"][name]
    with np.load(out) as z, np.load(prior) as ref:
        saved=json.loads(str(z["meta"]))
        for k,v in info.items():
            assert saved[k]==v
        assert saved["keys"]==json.loads(str(ref["meta"]))["keys"]
        peak=0.
        for side in graphs:
            peak=max(peak,validate(z,graphs["D"],occ,side,saved[side]))
            for key in ("x","G","P","Q","power","cap_deficit"):
                p=side+"_"+key
                np.testing.assert_array_equal(z[p][0],ref[p][0])
            np.testing.assert_array_equal(z[side+"_tgt"],ref[side+"_tgt"])
            assert saved[side]["audit"]["calls"]["systems"]==30*len(keys)
        if occ is None:
            assert saved["cross"]["systems"]==2*len(keys)
    return out.name,sha(out),peak


def main():
    global stamp,history,models,groups
    manifest=read(ROOT/"sealed.json")
    history=read(PREV/"synthetic.json")
    assert verified()==manifest["lock"]
    assert frozen.signature()==history["signature"]
    assert all(sha(PREV/f)==manifest["lock"]["signature"][f]
               for f in ("events.pt","synthetic.json"))
    stamp=dict(seal=sha(ROOT/"sealed.json"),code=sha(Path(__file__)),
               previous=sha(PREV/"synthetic.json"),validation=sha(PREV/"p2_certify.py"))
    models={(a,s):load(a,s) for a in MATCH for s in SEEDS}
    for (a,s),m in models.items():
        assert state(m.state_dict())==manifest["runs"][a+str(s)]["state"]
    frozen.pack=old.archive()
    groups,setup=frozen.inputs()
    for key,val in setup.items():
        assert val["keys"]==history["setup"][key]["keys"]
        if key in frozen.EVENTS:
            assert val["events"]==history["setup"][key]["events"]
    DIR.mkdir(exist_ok=True)
    jobs=[(split,a,s) for split in groups for a,s in models]
    tic=perf_counter()
    with get_context("fork").Pool(8) as pool:
        rows=pool.map(panel,jobs)
    assert len(set(file for file,_,_ in rows))==24
    assert verified()==manifest["lock"] and sha(ROOT/"sealed.json")==stamp["seal"]
    info=dict(signature=stamp,setup=setup,files={f:h for f,h,_ in rows},seconds=perf_counter()-tic,
              max_mass_error=max(r[2] for r in rows))
    save(ROOT/"synthetic.json",info)
    print("SCORED + VERIFIED",len(rows),info["seconds"],info["max_mass_error"],sha(ROOT/"synthetic.json"))


if __name__=="__main__":
    torch.set_num_threads(1)
    main()

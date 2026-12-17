"""Retrospective X7 attribution only. Future target identity is not a probe input."""
from itertools import product
from math import comb
from pathlib import Path

import numpy as np
import torch

from p2_trace_blocks import OUT, JOBS, SPLITS, models, sha, read, save


def follow(z,i,t0,first_loss,t):
    targets=z["target"][i]
    margin=z["features"][i,t,:,0]
    selected=z["members"][i,t]
    w=z["weight"][i,t]
    assert not selected[~targets].any() and not w[~selected].any()
    critical=targets&(margin<=margin[targets].min()+1.e-12)
    assert np.all(selected[critical])
    failed=z["cap_deficit"][i,first_loss]>1.e-6
    n,count,size=int(targets.sum()),int(failed.sum()),int(selected.sum())
    assert count>0 and np.all(targets[failed])
    hit=np.flatnonzero(failed)
    baserate=1.-comb(n-count,size)/comb(n,size)
    item=z["features"][i,t]
    return dict(t=t,lag=first_loss-t,delay=first_loss-t0,n=n,failing=count,ids=hit.tolist(),
        active=size,neff=1./np.sum(w*w),in_set=bool((selected&failed).any()),
        included=(selected&failed).sum().item(),top=bool((critical&failed).any()),
        top_w=bool(failed[w.argmax()]),mass=float(w[failed].sum()),uniform=count/n,
        chance=baserate,m0=float(margin[targets].min()),mf=float(margin[failed].min()),
        bound_s=float(item[failed,2].min()),bound_f=float(item[failed,3].min()),
        worst_gap=float(z["cap_deficit"][i,first_loss].max()),
        lower=int((margin[targets]<margin[failed].min()-1.e-12).sum()),
        theta=float(z["theta"][i,t]),shadow=float(z["p_value"][i,t]))


def replay(x,w):
    v=x@w["merge.0.weight"].T+w["merge.0.bias"]
    f=v*np.exp(-np.logaddexp(-v,0.))
    return (f@w["merge.2.weight"].T+w["merge.2.bias"])[...,0]


def decompose(inputs,baseline,model):
    # Exact Shapley split relative to a fixed D-training reference, on the logit scale.
    outputs={}
    for flags in product((0,1),repeat=3):
        mask=np.repeat(flags,[16,1,1]).astype(bool)
        outputs[flags]=replay(np.where(mask,inputs,baseline),model)
    score=np.zeros((len(inputs),3))
    for c in range(3):
        for mask,cur in outputs.items():
            if mask[c]:
                continue
            pick=list(mask)
            pick[c]=1
            score[:,c]+=(outputs[tuple(pick)]-cur)/(3*comb(2,sum(mask)))
    base=outputs[0,0,0]
    np.testing.assert_allclose(base+score.sum(1),outputs[1,1,1],rtol=1.e-11,atol=1.e-11)
    return score,base,outputs[1,1,1]


def study(key):
    small=OUT/"extract"
    entry=read(small/(key+".json"))
    assert sha(small/(key+".npz"))==entry["pack"]["data"]
    p={n:v.numpy() for n,v in models(key,"cpu")[2].state_dict().items()}
    trace=[];positions=[]
    with np.load(small/(key+".npz")) as pack:
        for policy in ("z","p"):
            training=[]
            for i in range(4):
                pre=f"train{i}/{policy}/"
                is_d=pack[pre+"d/cases"][:,2]==0
                training.append(pack[pre+"f/p_joint"][is_d])
            baseline=np.concatenate(training).mean(0)
            for part in SPLITS:
                prefix=part+"/"+policy+"/"
                path=OUT/key/f"{part}_{policy}.npz"
                assert sha(path)==entry["pack"]["details"][part]["receipt"]["files"][path.name]
                fields=["ok","cap_deficit","features","target","weight","members","p_value","theta"]
                with np.load(path) as src:
                    z={k:src[k] for k in fields}
                ids=pack[prefix+"d/row"]
                feat=pack[prefix+"f/p_joint"]
                impact,ref,output=decompose(feat,baseline,p)
                np.testing.assert_allclose(output,pack[prefix+"f/p_value"][:,0],rtol=1.e-11,atol=1.e-11)
                hold=pack[prefix+"f/p_feature"]
                learned=hold@p["merge.2.weight"].T
                bias=p["merge.2.bias"].item()
                np.testing.assert_allclose(learned[:,0]+bias,output,atol=1.e-10)
                for j,idx in enumerate(ids):
                    i=int(idx)
                    t=int(z["ok"][i].argmax())
                    exit_all=np.flatnonzero(~z["ok"][i]&(np.arange(16)>t))
                    exit_time=int(exit_all[0]) if len(exit_all) else 16
                    info=dict(label=key,policy=policy,split=part,index=i,tau=t,exit=exit_time)
                    positions.append(dict(**info,value=float(output[j]),base=float(ref[j]),
                            bias=bias,latent=float(learned[j,0]),pool=float(impact[j,0]),
                            energy=float(impact[j,1]),mass=float(impact[j,2])))
                    if exit_time<16:
                        steps=[follow(z,i,t,exit_time,k) for k in range(t,exit_time)]
                        trace.append(dict(**info,steps=steps))
    return dict(logits=positions,events=trace)


if __name__=="__main__":
    torch.set_num_threads(1)
    check=OUT/"extract/verified.json"
    assert sha(check)=="9417a56d516edbc22aa545296fff3c2e51281fd8d457d9947e19eef226f98aba"
    item=read(check)
    all_runs={}
    for key in JOBS:
        assert sha(OUT/"extract"/(key+".json"))==item["entries"][key]
        all_runs[key]=study(key)
        print(key,len(all_runs[key]["logits"]),len(all_runs[key]["events"]),flush=True)
    save(OUT/"extract/routes.json",dict(source=sha(check),code=sha(Path(__file__)),results=all_runs))
    print("ROUTES",sha(OUT/"extract/routes.json"))

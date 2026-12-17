"""X6 replay engine: no optimization, no cross-graph reduction in the decision."""
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from p2_center_lock import HERE, JOBS, OUT, TAGS, RULES, sha, frozen, save, read
from p2_factors import (Frozen, head, state, reference, signature, ops, count, check_ledger,
                        rollout, TOL)
from p2_factors_refine import BOUND, refine
from p2_factors_eval import panels
from p2_factors_admit import census
from p2_passive import certified_path_inputs, passive_mask


def check_sources():
    lock=frozen()
    assert sha(OUT/"directions.json")=="7c989746ce4a6e413f120b38daf00ba547705dbb2470eee4636cc49fbaf0b7f1"
    prior=OUT.parent/"micro_passive_20261215/gate.json"
    assert sha(prior)=="944d6490a278752ff9bf51801682a5ce9ab8fec04d5b9cc8cfe733f5945c3702"
    assert sha(HERE/"p2_passive.py")==read(prior)["lock"]["code"]["p2_passive.py"]
    sig=signature()
    assert sig==read(OUT.parent/"micro_factors_20261215/sealed.json")["stamp"]["gate"]["stamp"]["inputs"]
    assert lock["tags"]==TAGS
    return dict(sources=sig,engine=sha(Path(__file__)),directions=sha(OUT/"directions.json"),
                guard=sha(HERE/"p2_factors_refine.py"),passive=sha(HERE/"p2_passive.py"),
                panels=sha(HERE/"p2_factors_eval.py"), torch=str(torch.__version__))


def coefficients(key):
    view=read(OUT/"directions.json")["config"][key]["full"]
    vectors=np.concatenate([np.zeros((1,17))]+[np.asarray(view[f+"/"+r]["v"])
                           for f in ("A","B") for r in RULES])
    assert np.isfinite(vectors).all() and vectors.shape==(17,17)
    for i in range(1,17,4):
        np.testing.assert_allclose(vectors[i]+vectors[i+1],vectors[i+2],atol=1.e-14,rtol=0)
        assert not vectors[i,:16].any()
    return vectors


def models(key,device):
    s=int(key[-1])
    active=Frozen(s).to(device)
    reader=head(s).eval().requires_grad_(False).to(device)
    assert not active.training and not reader.training
    assert state(active.state_dict())==reference(key[:-1],s)["backbone"]
    assert state(reader.state_dict())==reference(key[:-1],s)["initial"]
    return active,reader


def hashes(pair):
    return [state(net.state_dict()) for net in pair]


@torch.no_grad()
def simulate(key, pair, graph, mask, landmark=False, codes=None):
    model,reader=pair
    device=next(reader.parameters()).device
    m=graph.batch_size
    v=coefficients(key)
    if codes is None:
        codes=np.arange(len(v))
    n=len(codes)
    indices=torch.arange(m).repeat(n)
    g=graph.slice(indices).to(device)
    occ=mask[indices].to(device) if mask is not None else None
    cert=passive_mask(graph)[indices].to(device)
    change=torch.tensor(v[codes],device=device).repeat_interleave(m,0)
    active=torch.full((n*m,),not landmark,dtype=torch.bool,device=device)
    coefs,hidden,switch=[],[],[]
    corrections=[]
    source=ops.physics.solve_microvascular_flow
    calls=[]
    def balance(d,batch,**kw):
        sol=source(d,batch,**kw)
        if (sol["mass_residual"]>=BOUND).any():
            orig=sol
            sol,nsteps=refine(orig,batch,d,kw.get("occluded_edge_mask"))
            for i in (orig["mass_residual"]>=BOUND).nonzero().flatten().tolist():
                corrections.append(dict(t=len(calls),graph=i%m,tag=TAGS[codes[i//m]],sweeps=nsteps,
                    before=float(orig["mass_residual"][i]),after=float(sol["mass_residual"][i]),
                    rel=float(sol["dissipation"][i]/orig["dissipation"][i]-1)))
        calls.append(None)
        if landmark:
            active.logical_or_(sol["cap_feasible"])
        return sol
    def replace_head(module,args,logits):
        assert not logits.any() and len(coefs)+1==len(calls)
        h=args[0]
        assert h.shape==(n*m,16)
        coefs.append(h)
        switch.append(active.clone())
        val=(h*change[:,:16]).sum(1)+change[:,16]
        return val.masked_fill(~active,0.)[:,None]

    def remember(module,args,out):
        hidden.append(out.reshape(n,m,-1))
    before=hashes(pair)
    net_hook=reader.merge[-1].register_forward_hook(replace_head)
    mem_hook=model.core.memory.register_forward_hook(remember)
    if device.type=="cuda":
        torch.cuda.synchronize()
    start=perf_counter()
    try:
        with patch.object(ops.physics,"solve_microvascular_flow",balance), certified_path_inputs(model,cert), count() as bill:
            e,r,ok,steps,records=rollout(model,reader,key[:-1],g,occ,True,True)
    finally:
        net_hook.remove()
        mem_hook.remove()
    if device.type=="cuda":
        torch.cuda.synchronize()
    elapsed=perf_counter()-start
    assert len(calls)==16 and len(hidden)==len(coefs)==len(switch)==15
    check_ledger(bill,n*m)
    assert before==hashes(pair)
    raw,actions=ops.compress(records),ops.compress(steps)
    b=torch.stack(coefs)
    change_logit=(b*change[None,:,:16]).sum(2)+change[None,:,16]
    which=torch.stack(switch)
    torch.testing.assert_close(change_logit.masked_fill(~which,0.).sigmoid(),actions["theta"],rtol=0.,atol=1.e-15)
    if landmark:
        assert torch.equal(which,ok[:-1].long().cumsum(0)>0)
    else:
        assert which.all()
    result=dict(**raw,**{k:actions[k] for k in ("theta","source","full","B","features","gain","weight")},
                feature=b,live=which,ok=ok,log_e=e,rho=r)
    if key.startswith("sq"):
        result["credit"]=actions["credit"]
    data={k:y.reshape(y.shape[0],n,m,*y.shape[2:]).transpose(0,1).contiguous().cpu().numpy()
          for k,y in result.items()}
    assert all(np.isfinite(y).all() for y in data.values())
    err=0.
    if landmark:
        assert codes[0]==0
        # Include the GRU write on the first accepted decision: it precedes the readout.
        first=torch.where(ok.any(0),ok.long().argmax(0),16).view(n,m)
        assert torch.equal(first,first[:1].expand_as(first))
        upto=torch.arange(15,device=device)[:,None,None]<=first[None]
        hid=torch.stack(hidden)
        err=float((hid-hid[:,:1]).abs().masked_fill(~upto[...,None],0.).max())
        assert err<1.e-10,err
        for field in ("x","Q","P","feature","source","full"):
            y=data[field]
            diff=abs(y-y[:1])
            use=np.arange(y.shape[1])[:,None]<=first[0].cpu().numpy()[None,:]
            assert diff[:,use].max(initial=0.)<1.e-9,field
    memo=dict(systems=dict(bill),wall=elapsed,corrections=corrections,hidden_err=err,
              weights=before,certificates=int(cert[:m].sum()),graphs=m,branches=n)
    return data,memo


def gate():
    imports=check_sources()
    tests={}
    for key in JOBS:
        seed=int(key[-1])
        g,mask,keys=next(census(seed))
        # Two conditions of several distinct graph and occlusion instances.
        pick=torch.tensor([0,1,6,12,14,15,20,26])
        order=torch.tensor([6,1,4,7,0,3,5,2])
        current={}
        runs=[]
        for dev in ("cpu","cuda"):
            pair=models(key,dev)
            d0,summary=simulate(key,pair,g.slice(pick),mask[pick])
            d1,other=simulate(key,pair,g.slice(pick[order]),mask[pick[order]])
            # The very same graph on its own. All arms are still distinct graph instances.
            only,single=simulate(key,pair,g.slice(pick[1:2]),mask[pick[1:2]])
            alone,individual=simulate(key,pair,g.slice(pick[1:2]),mask[pick[1:2]],codes=[2])
            via,after=simulate(key,pair,g.slice(pick),mask[pick],True)
            errors={}
            for k in ("theta","x","feature","power","ok"):
                a=d0[k].astype(float)
                e1=float(abs(a[:,:,order.numpy()]-d1[k]).max())
                e2=float(abs(a[:,:,1:2]-only[k]).max())
                e3=float(abs(a[2:3,:,1:2]-alone[k]).max())
                errors[k]=[e1,e2,e3]
                assert max(e1,e2,e3)<(2.e-6 if k=="power" else 2.e-7),(key,dev,k,errors[k])
            assert (d0["theta"][0]==.5).all()
            assert via["live"].any() and not via["live"].all()
            for j in range(1,17,4):
                log0=np.log(d0["theta"][:,0]/(1.-d0["theta"][:,0]))
                np.testing.assert_allclose(log0[j]+log0[j+1],log0[j+2],atol=2.e-12,rtol=0)
                assert np.ptp(d0["theta"][j])<1.e-14
                assert np.ptp(d0["theta"][j+1])>1.e-9
            runs.append(d0)
            current[dev]=dict(errors=errors,cost=[summary,other,single,individual,after])
        diff={}
        for k in ("x","theta","ok","Q","P"):
            x,y=[r[k].astype(float) for r in runs]
            diff[k]=float((abs(x-y)/(1+abs(x))).max())
            assert diff[k]<1.e-6,(key,k,diff[k])
        tests[key]=dict(results=current,cross=diff)
        print("GATE",key,diff,flush=True)
    save(OUT/"gate.json",dict(lock=imports,tests=tests,device=torch.cuda.get_device_name(0)))


if __name__=="__main__":
    torch.set_num_threads(1)
    gate()

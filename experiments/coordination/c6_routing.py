"""Separate message magnitude, common offset and sensitivity to binding at fixed states."""
import json
import sys
from pathlib import Path
import numpy as np
import torch

from experiments.coordination.policy_c3 import Coordinator
from experiments.coordination.wireless_external import score
from c6_attention import Message, forward

OUT=Path(__file__).resolve().parent
PANEL=Path("held/draws.npz")


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    batch=np.load(PANEL)
    h=torch.from_numpy(batch["h"][batch["ids"]]).cuda()
    x=torch.from_numpy(batch["p"]).cuda()
    sel=batch["stage"]==0
    ok=batch["feasible"]
    truth=np.load(OUT/"scores.npz")
    summary={}
    for seed in (0,1):
        key=f"both_{seed}"
        net=Coordinator().double()
        net.message=Message("both").double()
        net.load_state_dict(torch.load(OUT/(key+".pt"),weights_only=True,map_location="cpu")["net"])
        net.cuda().eval()
        rows=[]
        def hook(module,inputs,delta):
            if mode=="normal":
                o,r,e,w=inputs
                wrong=module.forward(o.roll(1,1),r,e,w.roll(1,1))
                p=r[...,5]
                raw=torch.logit(p)
                use=(raw+delta).sigmoid()
                valid=r[...,2]>1e-12
                a=delta.mean(1,True)
                centered=delta-a
                rows.append(torch.stack([delta.square(),centered.square(),(delta-wrong).square(),
                          (use-p).abs(),(use-(raw+wrong).sigmoid()).abs(),
                          (use-(raw+a).sigmoid()).abs(),valid.double()],2))
            elif mode=="mean":
                return delta.mean(1,True).expand_as(delta)
            elif mode=="center":
                return delta-delta.mean(1,True)
        handle=net.message.register_forward_hook(hook)
        measures={}
        for mode in ("normal","mean","center"):
            path=torch.cat([forward(net,g,p,trace=True) for g,p in zip(h.split(96),x.split(96))])
            metrics=score(batch["h"],path.cpu().numpy()[sel])
            if mode=="normal":
                np.testing.assert_allclose(metrics,truth[key][sel],atol=1e-8,rtol=1e-8)
            best=np.where(metrics[ok,:,2]<=1e-8,metrics[ok,:,0],-np.inf).max(1)
            measures[mode]=dict(count=int(np.isfinite(best).sum()),q3=int((best>=3).sum()),
                                rate=float(metrics[:,-1,0].mean()))
        handle.remove()
        vals=torch.cat([torch.stack(rows[i:i+15],1) for i in range(0,len(rows),15)])[sel]
        net.cpu()
        cpu=torch.cat([forward(net,g,p,trace=True) for g,p in zip(h[sel].cpu().split(64),x[sel].cpu().split(64))])
        local=score(batch["h"],cpu.numpy())
        gpu=truth[key][sel]
        def decisions(r):
            valid=r[:,:,2]<=1e-8
            return np.stack([valid,valid&(r[:,:,0]>=3),valid&(r[:,:,0]>=3.25)])
        measures["cpu"]=dict(max_error=float(np.abs(local-gpu).max()),
            cases=np.flatnonzero(np.abs(local-gpu).max((1,2))>1e-8).tolist(),
            changed=int((decisions(local)!=decisions(gpu)).sum()))
        full,center,shift,du,dw,dm,_=vals[vals[...,6]>0].mean(0).tolist()
        summary[key]=dict(spatial_rms=(center/full)**.5,shift_rms=(shift/full)**.5,
                          use_change=du,wrong_change=dw,mean_change=dm,measures=measures)
    print(summary)
    (OUT/"routing.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()

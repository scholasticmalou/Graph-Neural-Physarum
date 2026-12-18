"""Information removal only in the new C7 branch. Keep the original price and request."""
import sys
import json
import torch
import numpy as np
from c7_equal import ROOT,c,policy,forward
from c6_audit import measure


@torch.no_grad()
def main():
    lock=c.inputs()
    data=np.load("held/draws.npz")
    sel=data["stage"]==0
    h=data["h"][data["ids"]]
    bank=torch.from_numpy(h).cuda()
    x=torch.from_numpy(data['p']).cuda()
    ok=data["feasible"]
    ref=np.load(ROOT/'scores.npz')
    records={}
    for seed in (0,1):
        key=f'both_equal_{seed}'
        net=policy(seed,'both_equal','cuda',lock)
        net.load_state_dict(torch.load(ROOT/(key+'.pt'),map_location='cpu',weights_only=True)['net'])
        net.eval()
        for tag in ('original','edge_mean','resource_mean','both_mean'):
            def hook(mod,inputs):
                obj,res,edges,need=inputs
                if tag in ('edge_mean','both_mean'):
                    # Average over transmitters for each object; all pairs already connected.
                    edges=edges.mean(2,True).expand_as(edges)
                if tag in ('resource_mean','both_mean'):
                    res=res.mean(1,True).expand_as(res)
                return obj,res,edges,need
            handle=net.message.register_forward_pre_hook(hook)
            parts=[forward(net,g,p,True,trace=True) for g,p in zip(bank.split(96),x.split(96))]
            handle.remove()
            power,log=[torch.cat(v).cpu().numpy() for v in zip(*parts)]
            scores=measure(h,power)
            if tag=='original':
                np.testing.assert_allclose(scores,ref[key],atol=1e-10,rtol=0)
            if tag=='both_mean':
                np.testing.assert_allclose(scores,ref[f'frozen_{seed}'],atol=1e-8,rtol=1e-8)
            scores=scores[sel]
            valid=scores[ok,:,2]<=1e-8
            best=np.where(valid,scores[ok,:,0],-np.inf).max(1)
            records[key+'_'+tag]=dict(final=int(np.isfinite(best).sum()),q3=int((best>=3).sum()),
                rate=float(scores[:,-1,0].mean()),move=float(log[sel,:,1].mean()))
            print(key,tag,records[key+'_'+tag],flush=True)
    (ROOT/'binding.json').write_text(json.dumps(records,indent=2))


if __name__=='__main__':
    main()

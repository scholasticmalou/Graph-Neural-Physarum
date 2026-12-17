"""Port the sealed checkpoints; compare both implementations on the same batches."""
import os
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE if (HERE/"src").exists() else HERE.parents[1]))
import src
src.__path__.append(str(Path(os.environ["GENFP_X7"])/"src"))
from src.genfp_unified import GenFP
from src.genfp_response import Objects, Response, Equilibrium, Field
sys.path.insert(0,os.environ["GENFP_U2"])
from execute_eval import model
from execute_micro import core, ops, stream, rollout, sha, save, FIT, state

def restore(kind,seed):
    assert sha(FIT/"sealed.json")=="9d3876e022e57226b6ebd59118227e613e0e9061522c259337d9f49020f36ac2"
    actor,drive,layer=model(kind,seed)
    net=GenFP(kind=="local").double()
    source=actor.fixed["base"].core.state_dict()
    net.body.load_state_dict({k:v for k,v in source.items() if not k.startswith(("edge_fault.","node_fault."))})
    for target,old in ((net.drive,drive),(net.coord,actor.fixed["coord"]),(net.quota,actor.head),
                       (net.step,actor.fixed["step"]),(net.execution,layer)):
        target.load_state_dict(old.state_dict())
    return (actor,drive,layer), net.eval()


def micro(g,x,co,mask,pm):
    sol=ops.solved(g,co,mask,x)
    top=ops.topology(g)
    obj=Objects(True,g.edge_mask&g.capillary_mask,g.q_min_capillary,g.q_min_capillary.clamp_min(.1),1.,1.e-6)
    val=Field(sol["Q"],sol["P"])
    left,right=core.slope_pair(g,mask,co.to_native(x),sol["G"],x)
    response=Response(top,sol["G"],left,right,sol["dP"])
    pair=response.linear_reference(val,g.node_inflow)
    torch.testing.assert_close(pair.drop,sol["dP"])
    return Equilibrium(top,obj,val,pair,response,pm)


@torch.no_grad()
def gate(kind,seed,device,train):
    orig,net=restore(kind,seed)
    g,mask=train
    g=g.to(device)
    if mask is not None:
        mask=mask.to(device)
    saved=rollout(*(a.to(device) for a in orig),g,mask,True)
    pm=core.old.passive_mask(g)
    net.to(device)
    x=core.backbone.start(g)
    co=g.coordinates()
    hist=None
    diffs={}
    with ops.count() as bill:
        for t in range(15):
            eq=micro(g,x,co,mask,pm)
            y,hist,d=net(eq,co,x,hist)
            co.require_feasible(y)
            assert eq.response.calls["forward"]==4*len(x) and eq.response.calls["transpose"]==2*len(x)
            for key in ("theta","proposal","step_inputs","alpha","credit","y"):
                a=y if key=="y" else d["effect"] if key=="credit" else d[key]
                b=saved["actions"][t][key]
                diffs[key]=max(diffs.get(key,0.),float((a-b).abs().max()))
                if not torch.allclose(a,b,rtol=1e-6,atol=1e-7):
                    print("divergence",t,key,diffs,flush=True)
                    raise AssertionError((a-b).abs().max())
            x=y
    print(device,seed,kind,diffs,flush=True)
    return dict(signature=state(net.cpu().state_dict()),errors=diffs,ledger=dict(bill))


if __name__=="__main__":
    torch.set_num_threads(1)
    report={}
    for seed in (0,1):
        batches=stream(seed)
        clean=next(b for b in batches if b[-1] is None)
        injured=next(b for b in batches if b[-1] is not None and b[-1].any())
        for kind in ("global","local"):
            for device in ("cpu","cuda"):
                for k,batch in enumerate([clean,injured]):
                    report[f"{seed}_{kind}_{device}_{k}"]=gate(kind,seed,device,batch[1:])
            _,net=restore(kind,seed)
            torch.save(net.state_dict(),HERE/f"{kind}{seed}.pt")
    save(HERE/"micro_gate.json",report)
    print("PASS",len(report))

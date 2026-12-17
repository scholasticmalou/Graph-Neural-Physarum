"""Finite-response and invariance tests for the common graph update, before reading outcomes."""
from dataclasses import replace
import json

from common_domains import HERE, Electrical, Water, Thermal, thermal_inputs, digest, torch
from src.genfp_unified import GenFP, exposure
from src.genfp_response import Response, Field
from src.genfp_functional import TransportPair


def pins():
    paths=(list((HERE/"src").glob("*.py"))+list(HERE.glob("*.pt"))+
           [HERE/f for f in ("common_gate.py","common_domains.py","common_check.py",
                             "micro_gate.json","GENFP_U3_SHARED_2026-12-16.md")])
    return {str(p.relative_to(HERE)):digest(p) for p in paths}


def load(arm,seed):
    net=GenFP(arm=="local").double()
    net.load_state_dict(torch.load(HERE/f"{arm}{seed}.pt",map_location="cpu",weights_only=True))
    return net.eval()


def reverse(eq):
    # Flip all storage directions; signless material, margins and physical destinations must agree.
    r=eq.response
    top=replace(eq.top,edge_index=eq.top.edge_index.flip(1))
    pair=eq.transport
    flipped=TransportPair(-pair.flux,-pair.drop,-pair.reference_flux,-pair.reference_drop)
    rr=Response(top,r.k,r.negative,r.positive,-r.multiplier)
    rr.L=r.L
    return replace(eq,top=top,transport=flipped,response=rr,state=Field(-eq.state.q,eq.state.p))


def check(ds,net):
    x=ds.x
    eq,j=ds.solve(x,True)
    r=eq.response
    torch.manual_seed(305041)
    v=torch.randn_like(x)*x
    v=v-x*v.sum(1,True)
    step=1.e-4
    right,jr=ds.solve(x+step*v,False)
    left,jl=ds.solve(x-step*v,False)
    pulse=r.pulse(v)
    delta,=r.forward(pulse)
    def rel(a,b):
        return float(((a-b).abs().amax(1)/b.abs().amax(1).clamp_min(1.e-10)).max())
    dq=rel((right.state.q-left.state.q)/(2*step),delta.q)
    dp=rel((right.state.p-left.state.p)/(2*step),delta.p)
    scale=10. if eq.cost_weights is not None else j
    cost=float(((jr-jl)/(2*step*scale)-eq.slope(pulse,delta)).abs().max())
    a,b=torch.randn_like(delta.q),torch.randn_like(delta.p)
    dual=float(((a*delta.q).sum(1)+(b*delta.p).sum(1)-(r.transpose(a,b)*pulse).sum(1)).abs().max())
    assert max(dq,dp)<.002 and cost<1.e-4 and dual<1.e-7,(ds.label,dp,dq,cost,dual)
    y,h,d=net(eq,ds.co,x)
    ds.co.require_feasible(y)
    with torch.no_grad():
        yflip=net(reverse(eq),ds.co,x)[0]
        diff=float((yflip-y).abs().max())
        assert diff<1.e-8,diff
        s,f=d["s"],d["f"]
        obj=eq.service
        current=obj.margin(eq.state)
        ms,mf=[obj.margin(eq.estimate(t)) for t in r.forward(r.pulse(s-x),r.pulse(f-x))]
        from src.genfp_unified import focus
        w,_=focus(current,ms,mf,obj.mask)
        mismatch=((w*(mf-ms)).sum(1)-d["credit"].sum(1)).abs().max().item()
        assert mismatch<1e-6,mismatch
    net.zero_grad(set_to_none=True)
    (y*torch.randn_like(y)).sum().backward()
    grads=[p.grad for p in net.parameters()]
    assert all(g is not None and g.isfinite().all() for g in grads)
    assert net.body.memory.weight_ih.grad.abs().max()>0
    out=dict(dq=dq,dp=dp,slope=cost,dual=dual,flip=diff,credit=mismatch,grad=float(net.body.memory.weight_ih.grad.norm()))
    print(ds.label,out,flush=True)
    return out


if __name__=="__main__":
    torch.set_num_threads(1)
    proof=pins()
    net=load("local",0)
    report=[]
    for mode in ("M","D","N"):
        for exponent in (.5,1.5):
            report.append(check(Electrical(24,exponent,mode),net))
    for head in (100,85):
        report.append(check(Water(22,head),net))
    for i,t in enumerate(thermal_inputs()):
        report.append(check(Thermal(*t),net))
        if i==7:
            break
    assert proof==pins()
    (HERE/"checks.json").write_text(json.dumps(dict(proof=proof,tests=report),indent=2))
    print("PASS",len(report))

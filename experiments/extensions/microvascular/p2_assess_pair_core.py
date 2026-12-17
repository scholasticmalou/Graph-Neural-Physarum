"""Decision-only comparisons on frozen allocations, with no access to future fields."""
import torch
import p2_factors_frozen as ops


TOL=1.e-6
TIE=1.e-12
RESERVE=.02
RULES=("A","B","Power","State","Direct","Chord","Pair","Floor")


def compare(keys):
    """Two lexicographic keys per decision; True selects B, ties keep A."""
    assert keys.ndim==3 and keys.shape[1]==2 and torch.isfinite(keys).all()
    out=torch.zeros_like(keys[:,0,0],dtype=torch.bool)
    for col in reversed(range(keys.size(-1))):
        diff=keys[:,0,col]-keys[:,1,col]
        out=torch.where(diff.abs()<=TIE,out,diff>0)
    return out


def margin(q,cap,floor):
    return ((q.abs()-floor+TOL)/floor.clamp_min(.1)).masked_fill(~cap,0.)


def key(m,b,cost):
    return torch.stack(((-m).relu().amax(-1),(b-m).relu().amax(-1),cost),-1)


def intervals(g,dx,qx,cap,floor):
    """Conditional D bounds only, for a specified candidate conductance g.
    Zero entries denote padding. Neither a singular solve nor a posterior field is used.
    """
    assert (g>=0).all() and ((g>0)|((dx==0)&(qx==0)&~cap)).all()
    px=(qx*dx).sum(-1)
    direct=g*dx
    u=(direct*dx).sum(-1)
    v=(qx.square()/torch.where(g>0,g,1.)).sum(-1)
    assert (px>0).all() and (v>0).all()
    c=px/v
    low=c*px
    assert (u>=low-1.e-10*px).all()
    center=.5*(direct+c[...,None]*qx)
    # Squared residual is stable even when the two energy bounds coincide.
    gap=((direct-c[...,None]*qx).square()/torch.where(g>0,g,1.)).sum(-1)
    torch.testing.assert_close(gap,u-low,atol=1.e-8,rtol=1.e-10)
    radius=.5*torch.sqrt(gap[...,None]*g)
    bottom=(center.abs()-radius).relu()
    top=center.abs()+radius
    cut=floor-TOL
    safe=cap&(bottom>=cut)
    bad=cap&(top<cut)
    assert not (safe&bad).any()
    ok=(safe|~cap).all(-1)
    fail=bad.any(-1)
    status=ok.to(torch.int8)-fail.to(torch.int8)
    both=ok.all(-1)
    a=(ok[:,0]&fail[:,1])|(both&(u[:,0]<low[:,1]-TIE*px[:,0]))
    b=(ok[:,1]&fail[:,0])|(both&(u[:,1]<low[:,0]-TIE*px[:,0]))
    assert not (a&b).any()
    return dict(lower=low,upper=u,center=center,radius=radius,good=safe,bad=bad,
                status=status,order=b.to(torch.int8)-a.to(torch.int8))


def decisions(m0,cap,measures,cost):
    protected=m0[:,None].clamp(min=0,max=RESERVE)
    terms={k:key(m,protected,cost) for k,m in measures.items()}
    keep=torch.zeros(cost.size(0),device=cost.device,dtype=torch.bool)
    select=dict(A=keep,B=~keep,Power=compare(cost[...,None]),State=m0.masked_fill(~cap,torch.inf).amin(1)<=RESERVE)
    select.update({k:compare(v) for k,v in terms.items()})
    select["Floor"]=compare(terms["Pair"][...,[0,2]])
    assert tuple(select)==RULES
    return {**{"use_"+k:v for k,v in select.items()},**{"key_"+k:v for k,v in terms.items()}}


def projects(arm,state):
    s,f=state["source"],state["full"]
    a=state["p_value"].sigmoid()
    alt=torch.full_like(a,.5)
    if arm=="h":
        project=lambda h:(1.-h[:,None])*s+h[:,None]*f
    else:
        assert arm=="sq"
        project=lambda h:ops.allocate(s,f,state["credit"],h,soft=True)
    x,y=project(a),project(alt)
    for z,t in ((x,a),(y,alt)):
        ops.check_mass(z,s,f,t)
    return torch.stack((x,y),1),torch.stack((a,alt),1)


def charge(flow,co,graph,state,z):
    # One constitutive evaluation per candidate, using the same law as X3/X7.
    gx=ops.nominal(graph,co,state["x"]).masked_fill(~flow.edge,1.)
    return torch.stack([state["G"]*(ops.nominal(graph,co,item)/gx) for item in z.unbind(1)],1)


def locally(flow,G,drop,q,gy):
    return torch.stack([q+flow.response(G,(g-G)*drop) for g in gy.unbind(1)],1)


def assess(arm,graph,state):
    assert not graph.node_inflow.any() and graph.fixed_mask.any(1).all()
    flow,co=ops.Flow(graph),graph.coordinates()
    co.require_feasible(state["x"])
    z,alpha=projects(arm,state)
    for item in z.unbind(1):
        co.require_feasible(item)
    q,G=state["Q"],state["G"]
    dp=flow.drop(state["P"])
    torch.testing.assert_close(q,G*dp,atol=1.e-10,rtol=1.e-10)
    assert (flow.net(q).abs()<1.e-8).all()
    gx=charge(flow,co,graph,state,z)
    assert ((gx>0)==flow.edge[:,None]).all()
    px=(q*dp).sum(-1)
    cap,floor=flow.cap,flow.min
    m0=margin(q,cap,floor)
    assert (m0>=-TIE).all()
    cert=intervals(gx,dp[:,None],q[:,None],cap[:,None],floor[:,None])
    direct=gx*dp[:,None]
    chord=(1.-alpha[...,None])*state["qs"][:,None]+alpha[...,None]*state["qf"][:,None]
    pair=locally(flow,G,dp,q,gx)
    m={k:margin(v,cap[:,None],floor[:,None]) for k,v in
       (("Direct",direct),("Chord",chord),("Pair",pair))}
    u=cert["upper"]/px[:,None]
    choice=decisions(m0,cap,m,u)
    return dict(y=z,alpha=alpha,gx=gx,q=q,G=G,drop=dp,cap=cap,floor=floor,m0=m0,
                x=state["x"],px=px,cost=u,q_s=state["qs"],q_f=state["qf"],
                q_direct=direct,q_pair=pair,q_chord=chord,edge=flow.edge,free=flow.free,
                u=flow.u,v=flow.v,**choice,**{"cert_"+k:v for k,v in cert.items()})

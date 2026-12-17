"""X24. Inject local or global constitutive tangents in the sealed X22 data flow."""
from collections import Counter
from pathlib import Path
import os
import sys

BASE = Path(__file__).resolve().parent
X22 = Path(os.environ["GENFP_X22"])
sys.path.insert(0, str(X22))
import p2_x22_eval as source
from p2_x22_model import (original, torch, read, save, sha, state, batches, stack,
                          audit, capture, blocks, differentiate, frozen)
from p2_x20_model import ops, np, backbone, control, old
from p2_x19_model import design

SPEC = BASE/"GENFP_MICRO_FEEDBACK_TRANSFER_2026-12-16.md"
PARENT = "abd2ba6ff81f184a75bbc1d14f8285af8734bf9f2853e6a68fb8a8c65ffa1324"
STATES = ("fb52abdf1122e452705a3bd67a5582abaa08e9e36ffde86485df04e5bbae8d1f",
          "0a3b9bffedb7838ae54a9f5a887353db23418ef60fc58f05e267fd1b5e7d7f9b")
ARMS = ("ref", "proposal", "execution", "both", "local", "brake")
RAY = (1., .875, .75, .625, .5, .375, .25, .125, .0625, 0.)


def require(value, message):
    if not value:
        raise ValueError(message)


def fingerprint():
    release = X22/"release/complete.json"
    require(__debug__ and sha(release) == PARENT, "unsealed source")
    require(read(release)["lock"] == source.contract(), "X22 sources changed")
    return dict(parent=PARENT, model=sha(Path(__file__)), spec=sha(SPEC),
                gate=sha(BASE/"p2_feedback_gate.py"), torch=str(torch.__version__))


def inherited(seed):
    require(seed in (0,1) and sha(X22/f"fit/joint{seed}/e24.pt") == STATES[seed], "wrong weight file")
    net = source.load(seed)
    require(not any(p.requires_grad for p in net.parameters()) and
            sum(p.numel() for p in net.parameters()) == 27861, "not frozen X22")
    return net


def slope_pair(g, occluded, diameter, conductance, x):
    # Pointwise JVP of viscosity only. No optimization loss or candidate field.
    ratio = torch.ones_like(diameter)
    if occluded is not None:
        ratio = ratio.masked_fill(occluded & g.edge_mask, .05)
    raw = diameter * ratio
    d = raw.clamp_min(1.5)
    def viscosity(v):
        return ops.physics.apparent_viscosity_cp(v, g.hematocrit, in_vivo=g.in_vivo)
    mu, dmu = torch.func.jvp(viscosity, (d,), (torch.ones_like(d),))
    base = conductance / (2*x.masked_fill(~g.edge_mask, 1.))
    right = base*(4-d*dmu/mu)
    left = torch.where(d == 2., 4*base, right)
    return left.masked_fill(raw <= 1.5, 0.), right.masked_fill(raw < 1.5, 0.)


def factor(flow, G):
    n = flow.free.size(1)
    batch = torch.arange(len(G), device=G.device)[:,None]
    mat = G.new_zeros(len(G),n,n)
    for start,end in [(flow.u,flow.v),(flow.v,flow.u)]:
        mat.index_put_((batch,start,end),-G,accumulate=True)
    mat.masked_fill_(~(flow.free[:,None] & flow.free[:,:,None]),0.)
    mat.diagonal(dim1=1,dim2=2).copy_(flow.net(G,degree=True).masked_fill(~flow.free,1.))
    L, status = torch.linalg.cholesky_ex(mat)
    require(not status.any(), "unanchored or singular response")
    return L


class Response:
    """Current factor shared by both proposals, credit, and execution. No lookahead solve."""
    def __init__(self, g, mask, flow, co, x, sol, book, local=False):
        self.flow, self.G, self.book = flow, sol["G"], book
        self.dp = sol["dP"]
        require(co.exponent == 2., "wrong material chart")
        self.neg, self.pos = slope_pair(g, mask, co.to_native(x), self.G, x)
        self.L = None if local else factor(flow,self.G)
        book["factor"] += 0 if local else len(x)
        book["law"] += len(x)

    def pulse(self,v):
        return torch.where(v<0, self.neg, self.pos)*v*self.dp

    def solve(self, rhs, label):
        if self.L is None:
            return [self.flow.approx(self.G,r) for r in rhs]
        self.book[label] += len(self.G)*len(rhs)
        return torch.cholesky_solve(torch.stack(rhs,dim=2),self.L).unbind(2)

    def forward(self, *pulses):
        fields = self.solve([self.flow.net(b) for b in pulses], "forward")
        return [b-self.G*self.flow.drop(p) for b,p in zip(pulses,fields,strict=True)]

    def transpose(self,ell):
        p, = self.solve([self.flow.net(self.G*ell)], "transpose")
        return ell-self.flow.drop(p)


def attribution(flow,resp,sol,x,s,f,prev,history,h,g,top,pm,net):
    q = sol["Q"]
    bs,bf = resp.pulse(s-x),resp.pulse(f-x)
    ds,df = resp.forward(bs,bf)
    qs,qf = q+ds,q+df
    _,w,_ = ops.targets(flow,q,qs,qf)
    features = ops.objects(flow,q,qs,qf,prev)
    err = torch.zeros_like(q) if history is None else (
          (q.abs()-history.abs())/flow.scale).masked_fill(~flow.cap,0.)
    ell = w*ops.sign_secant(qf,qs)/flow.scale
    credit = (bf-bs)*resp.transpose(ell)
    packet = dict(source=s,full=f,weight=w,features=features,error=err,q_s=qs,q_f=qf,
                  credit=credit,hidden=h,B=ops.tv(s,f))
    u,feat = design(g,flow,top,sol,x,pm,packet)
    change = 10*net.fixed["coord"](feat[...,:50]).squeeze(2).tanh().masked_fill(~flow.edge,0.)
    packet.update(raw=u+change,rank=u,context=feat[:,0,50:],change=change,mu=x.new_zeros(len(x)))
    return packet


def predicted_margin(flow,q):
    return ((q.abs()-flow.min+1.e-6)/flow.scale).masked_fill(~flow.cap,torch.inf).amin(-1)


def brake(flow,q,dq,alpha):
    # Only a currently served state can enter the shrink-only mechanical comparator.
    rate = alpha[:,None]*alpha.new_tensor(RAY)
    safe = predicted_margin(flow,q[None]+rate.T[...,None]*dq[None])>=0
    index = safe.to(torch.int64).argmax(dim=0)
    largest = rate.gather(1,index[:,None])[:,0]
    return torch.where(predicted_margin(flow,q)>=0, largest, alpha)


def validate_bill(book,arm,n):
    assert book["law"] == 15*n*(arm!="ref")
    assert book["factor"] == 15*n*(arm not in ("ref","local"))
    assert book["transpose"] == 15*n*(arm in ("proposal","both"))
    cols = {"ref":0,"local":0,"proposal":2,"execution":1,"both":3,"brake":1}
    assert book["forward"] == 15*n*cols[arm]


def rollout(net, g, mask, arm, record=False):
    require(arm in ARMS, "unknown feedback arm")
    pro = arm in ("proposal","both","local")
    exe = arm in ("execution","both","local")
    co,flow,top = g.coordinates(),ops.Flow(g),ops.topology(g)
    x = backbone.start(g)
    views = tuple(p[None].expand(g.batch_size,*p.shape) for p in net.head.parameters())
    w,b,v,c = views
    h = history = previous = None
    pm = old.passive_mask(g)
    frames,actions,power,margin = [],[],[],[]
    book = Counter()
    with old.certified_path_inputs(net.fixed["base"],pm), old.guard() as fixes, ops.count() as ledger:
        for t in range(16):
            sol = ops.solved(g,co,mask,x)
            q,p = sol["Q"],sol["dissipation"]*ops.POWER
            m = (q.abs()-flow.min+1.e-6)/flow.scale
            power.append(p)
            margin.append(m.masked_fill(~flow.cap,torch.inf).amin(1))
            if record:
                frames.append(dict(x=x,power=p,**{k:sol[k] for k in ("Q","P","G","cap_deficit")}))
            if t==15:
                break
            s,f,h = ops.propose(net.fixed["base"],g,top,co,x,sol,h)
            if arm!="ref":
                resp = Response(g,mask,flow,co,x,sol,book,arm=="local")
            if pro:
                a = attribution(flow,resp,sol,x,s,f,previous,history,h,g,top,pm,net)
            else:
                a = net.ingredients(g,flow,top,co,x,sol,h,s,f,previous,history,pm)
            previous = a["features"][...,0]
            z = torch.tanh(torch.bmm(w,a["context"][:,:,None]).squeeze(2)+b)
            eta = 6*((v[:,0]*z).sum(1)+c[:,0])
            theta = eta.sigmoid()
            proposal = old.settle(s,f,a["raw"],theta)
            co.require_feasible(proposal)
            bill = ops.check_mass(proposal,s,f,theta)
            if exe or arm=="brake":
                dq, = resp.forward(resp.pulse(proposal-x))
            preview = q+dq if exe else old.parent.realized_preview(flow,g,co,x,proposal,sol)
            inputs,peak,pred = old.features(g,flow,sol,x,proposal,preview,a,m)
            inputs = control(inputs,"ratio10")
            original_alpha = net.fixed["step"](inputs).squeeze(1).sigmoid()
            alpha = brake(flow,q,dq,original_alpha) if arm=="brake" else original_alpha
            y = x+alpha[:,None]*(proposal-x)
            co.require_feasible(y)
            planned,move = ops.tv(proposal,x),ops.tv(y,x)
            assert (move-alpha*planned).abs().max()<2.e-12
            if t<14 or record:
                history = q+alpha[:,None]*dq if exe else old.parent.realized_preview(flow,g,co,x,y,sol)
            action = dict(eta=eta,alpha=alpha,theta=theta,planned=planned,move=move,
                          mass=bill["err"],pred=pred)
            if record:
                action.update(a,inputs=inputs,proposal=proposal,preview=preview,peak=peak,
                              original_alpha=original_alpha,executed_preview=history)
                if arm=="brake":
                    action["brake_preview"] = q+original_alpha[:,None]*dq
            actions.append(action)
            x = y
    validate_bill(book,arm,len(x))
    ops.check_ledger(ledger,g.batch_size)
    P,M = torch.stack(power),torch.stack(margin)
    ell = (P[1:]/P[:1]).log()
    loss = old.parent.shaped(M[1:],ell)
    assert torch.isfinite(loss).all()
    return dict(loss=loss,ell=ell,margin=M,ok=M>=0,frames=frames,actions=actions,views=views,
                info=dict(ledger=dict(ledger),response=dict(book),fixes=fixes))

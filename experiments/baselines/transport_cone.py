"""FSNet SOCP admission on the convex Bohn-Magnasco subfamily, not native-paper scoring."""
from pathlib import Path
import math
import torch
from torch import nn
from experiments.baselines.fsnet_water import SOLVER, DIFF_ITERS, DISTANCE_WEIGHT
from experiments.baselines.external_admission import AUTHOR, load_author_solver
from experiments.baselines.native_lattice import lattice,equilibrate
from experiments.baselines.matrix_fit import sha, save, ROOT


class TransportCone:
    """Free variables (flow, conductance, epigraph) in scaled coordinates, no physical projection."""
    def __init__(self,A,gamma):
        if gamma not in (1.,2.):
            raise ValueError("Only convex gamma=1 or 2 has this representation")
        self.A,self.gamma = A,gamma
        self.e = A.shape[0]
        self.calls = 0

    def encode(self,q,k,t):
        return torch.cat([math.sqrt(self.e)*q,k,self.e*t],-1)

    def decode(self,y):
        q,k,t = y.chunk(3,dim=1)
        return q/math.sqrt(self.e),k,t/self.e

    def eq_resid(self,b,y):
        q,k,_ = self.decode(y)
        balance = (q@self.A-b)[:,1:]*math.sqrt(self.e)
        if self.gamma==1.:
            return torch.cat([balance,(k.sum(1,True)-self.e)/math.sqrt(self.e)],1)
        return balance

    def ineq_resid(self,b,y):
        self.calls += 1
        q,k,t = y.chunk(3,dim=1)
        violation = torch.linalg.vector_norm(torch.stack((2*q,t-k),2),dim=2)-(t+k)
        if self.gamma==2.:
            violation = torch.cat([violation,k.norm(dim=1,keepdim=True)-math.sqrt(self.e)],1)
        return violation.relu()

    def objective(self,y):
        return self.decode(y)[-1].sum(1)

    @torch.no_grad()
    def verify(self,b,y):
        q,k,t = self.decode(y)
        balance = (q@self.A-b).abs().amax(1)
        cone = (torch.linalg.vector_norm(torch.stack((2*q,t-k),2),dim=2)-(t+k)).relu().amax(1)
        budget = k.pow(self.gamma).sum(1)-self.e
        excess = (budget.abs() if self.gamma==1 else budget.relu())/self.e
        valid = (torch.stack([balance,cone,excess])<=1.e-6).all(0)&(k>=0).all(1)&(t>=0).all(1)
        records = []
        for i in range(len(y)):
            record = dict(balance=float(balance[i]),cone=float(cone[i]),budget=float(excess[i]),
                          certified=bool(valid[i]),epigraph=float(t[i].sum()),physical=None,solves=0)
            if valid[i] and k[i].sum()>0:
                # Spend the remaining budget only after independently certifying the original SOCP.
                design = k[i]/k[i].pow(self.gamma).mean().pow(1/self.gamma)
                record["solves"] = 1
                cost,_,_ = equilibrate(self.A.numpy(),b[i].numpy(),design.numpy())
                record["physical"] = cost
            records.append(record)
        return records


def smoke(gamma):
    torch.manual_seed(181618)
    _,A,b,_ = lattice(1)
    cone = TransportCone(torch.from_numpy(A),gamma)
    x = torch.from_numpy(b)[None]
    cost,q,_ = equilibrate(A,b,torch.ones(len(A)).numpy())
    q = torch.from_numpy(q)[None]
    exact = cone.encode(q,torch.ones_like(q),q.square())
    check = cone.verify(x,exact)[0]
    assert check["certified"] and abs(check["physical"]-cost)<1.e-10
    assert cone.eq_resid(x,exact).abs().max()<1.e-9 and cone.ineq_resid(x,exact).max()<1.e-9
    solver = load_author_solver(AUTHOR)
    config = solver.LBFGSConfig(**SOLVER)
    # The uniform witness above is never used as input, loss, initialization or correction.
    net = nn.Sequential(nn.Linear(len(b),64),nn.ReLU(),nn.Linear(64,len(A)*3)).double()
    proposal = net(x)
    cone.calls = 0
    train = solver.hybrid_lbfgs_solve(x,proposal,cone,max_diff_iter=DIFF_ITERS,config=config)
    penalty = DISTANCE_WEIGHT*(train-proposal).square().sum(1).mean()
    pre = cone.ineq_resid(x,proposal).square().sum(1).mean()
    if pre.detach()>=1.e3:
        penalty = penalty+10.*pre
    loss = cone.objective(train).mean()+penalty
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(net.parameters(),float("inf"),error_if_nonfinite=True)
    assert grad>0
    train_calls,cone.calls = cone.calls,0
    final = solver.nondiff_lbfgs_solve(x,proposal.detach(),cone,config=config)
    return dict(gamma=gamma,n=len(b),edges=len(A),witness=check,train_calls=train_calls,grad=float(grad),
                repair_calls=cone.calls,proposal=cone.verify(x,proposal)[0],returned=cone.verify(x,final)[0])


if __name__=="__main__":
    torch.set_num_threads(1)
    report = dict(code=sha(Path(__file__)),author=sha(AUTHOR),rows=[smoke(g) for g in (1.,2.)])
    ROOT.mkdir(exist_ok=True)
    save(ROOT/"cone.json",report)
    print(report)

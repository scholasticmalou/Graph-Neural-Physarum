"""C4-B: independent GD-Net S-shape LP admission, not a trained GD-Net score."""
import ast
import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.special import softmax
import torch

ROOT = Path("archive/genfp_baseline_coverage_20261217")
PAPER = Path("experiments/protocols/GENFP_BASELINE_COVERAGE_2026-12-17.md")
UPSTREAM = Path("_tmp/gd_net_841138")
PIN = "841138a6fb92e071fbff9ec1e69e373de8baa960"
FILES = {
    "helper.py": "34c44317801b92f887a2f56d674cfda20992e328680a343910a885af9786bf28",
    "test_model3.py": "7b399734933663f30dcc2197b9c7853abc0008a2c5e289022290ff1b41dbae46",
    "test_covering.py": "3bf826ca87cb09c2940e509dc70d7d995697dd4741ac43244aaebe3c337fc007",
}
SEED = 20261217
TOL = 1e-7


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def upstream(file, symbol):
    path = UPSTREAM/file
    assert digest(path)==FILES[file]
    # Only the audited generator and repair functions. Never run training on import.
    tree = ast.parse(path.read_bytes())
    func, = [v for v in ast.walk(tree) if isinstance(v,ast.FunctionDef) and v.name==symbol]
    tree.body = [func]
    scope = dict(np=np,torch=torch,time=time)
    exec(compile(tree,str(path),"exec"),scope)
    return scope[symbol]


def violation(a,x,packing):
    if not np.isfinite(x).all():
        return np.inf
    return float(max(0.,-x.min(),((a@x-1)*(1 if packing else -1)).max()))


def optimum(a,packing):
    sense = 1 if packing else -1
    res=linprog(-sense*np.ones(a.shape[1]),A_ub=sense*a,b_ub=sense*np.ones(len(a)),
                bounds=(0.,None),method="highs",options={"primal_feasibility_tolerance":1e-9,
                                                        "dual_feasibility_tolerance":1e-9})
    if not res.success:
        raise ValueError(res.message)
    return res.x


def certified(a,packing):
    x=optimum(a,packing)
    y=optimum(a.T,not packing)
    err=max(violation(a,x,packing),violation(a.T,y,not packing))
    gap=abs(x.sum()-y.sum())/x.sum()
    assert x.sum()>0 and gap<=TOL and err<=TOL
    return x,y,float(err),float(gap)


def prices(a,packing):
    # A simplex direction z is scaled to the first binding packing / covering row.
    # Start uniform. Follow the price of crowded / underserved rows, same 16 evaluations.
    sign=1 if packing else -1
    logits=np.zeros(a.shape[1])
    best=None
    for i in range(1,17):
        direction=softmax(logits)
        load=a@direction
        scalar=(load.max() if packing else load.min())
        if scalar<=0:
            raise ValueError("Empty support")
        v=direction/scalar
        if best is None or sign*(v.sum()-best.sum())>0:
            best=v
        if i in (1,4,8,16):
            yield i,best
        if i<16:
            logits-=sign*(a.T@softmax(sign*load/.02))/np.sqrt(i)


def repair_gate(packing):
    source="test_model3.py" if packing else "test_covering.py"
    f=upstream(source,"restore_feas_LP")
    def run(a,x):
        try:
            result=f(torch.tensor(a,dtype=torch.double),torch.tensor(x,dtype=torch.double)[:,None])
            return violation(a,result.numpy().ravel(),packing)
        except ZeroDivisionError:
            return "zero_division"
    # The same two rows, with a unique violation. Reordering the rows preserves the LP.
    a=np.array([[.5,0.],[1.,1.]]) if packing else np.array([[1.,0.],[0.,1.]])
    x=np.array([.8,.8]) if packing else np.array([1.,.5])
    return dict(last=run(a,x),first=run(a[::-1].copy(),x),
                zero=run(a,np.zeros(2)),
                unit_cap=run(.5*np.eye(2),np.array([2.,2.])))


def main():
    torch.set_num_threads(1)
    gen=upstream("helper.py","gen_gen_lp")
    rng=np.random.default_rng(SEED)
    np.random.seed(SEED)
    ROOT.mkdir(exist_ok=True,parents=True)
    rows,arrays=[],{}
    gate={}
    started=time.perf_counter()
    for task,packing in [("packing",True),("covering",False)]:
        gate[task]=repair_gate(packing)
        for i in range(100):
            m,n=map(int,rng.integers(50,71,size=2))
            a=gen(n,m,.6).numpy()
            assert (a.max(0)>0).all() and (a.max(1)>0).all()
            x,y,err,gap=certified(a,packing)
            case=f"{task}/{i:03d}"
            arrays[case+"/A"]=a
            arrays[case+"/x"]=x
            arrays[case+"/dual"]=y
            for k,z in prices(a,packing):
                residual=violation(a,z,packing)
                assert residual<=TOL
                arrays[f"{case}/z{k}"]=z
                rows.append(dict(task=task,case=case,cut=k,m=m,n=n,density=np.mean(a>0),
                    matrix=sha256(a.tobytes()).hexdigest(),opt=x.sum(),dual=y.sum(),max_violation=err,
                    primal_dual_gap=gap,objective=z.sum(),violation=residual,
                    relative_gap=abs(z.sum()/x.sum()-1)))
    assert len({r["matrix"] for r in rows})==200
    with (ROOT/"lp_cases.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(ROOT/"lp_solutions.npz",**arrays)
    record=dict(seed=SEED,revision=PIN,source=FILES,protocol=digest(PAPER),script=digest(__file__),
                scipy=scipy.__version__,numpy=np.__version__,torch=torch.__version__,
                elapsed_s=time.perf_counter()-started,repairs=gate,
                files={f:digest(ROOT/f) for f in ("lp_cases.csv","lp_solutions.npz")})
    (ROOT/"lp_gate.json").write_text(json.dumps(record,indent=2,allow_nan=False))
    print(record)


if __name__=="__main__":
    main()

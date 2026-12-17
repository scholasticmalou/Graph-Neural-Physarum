"""Run the pinned CDU cold WMMSE-ADMM, observing only completed BCD iterates."""
import ast
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.coordination.wireless_external import UP, OUT, panel, score, sha, write

REV = "09d5943f834cb029c1e8e3964ff355411e0ed66f"
SOURCES = {"wmmse.py":"2131cdd27c7340f498782a9752d98d36db5dcf94cb1fc2ebf31caec43edce2d0",
           "wmmse_qos_admm.py":"0d336e1052328011ac01950b20dff2b6b9241ea6c8ac7c5993ae0dfeda65c7c2"}
PM = .001
NOISE = 20e6 * 10**(-204/10)
BLOCK = 8
N = 50
JOBS = 12


def reference(log=None):
    # Import only the three upstream numerical functions (no plotting, wandb or I/O).
    scope = dict(torch=torch,np=np,log=log)
    for name,signature in SOURCES.items():
        p = UP/"core"/name
        assert sha(p)==signature
        tree = ast.parse(p.read_text())
        tree.body = [node for node in tree.body if isinstance(node,ast.FunctionDef)
                     and node.name in ("extract_gain_matrix","_x_of_tau","wmmse_qos_admm")]
        if log is not None and name=="wmmse_qos_admm.py":
            outer, = [node for node in tree.body[-1].body if isinstance(node,ast.For)]
            outer.body.append(ast.parse("log(v)").body[0])
        exec(compile(tree,str(p),"exec"),scope)
    return scope["wmmse_qos_admm"]


def adjacency(h):
    """h[rx,tx] is dimensionless; author uses watt power and gains indexed [tx,rx]."""
    g = torch.as_tensor(h,dtype=torch.double)*(NOISE/PM)
    m = g.shape[-1]
    out = g.new_zeros((len(h),2*m,2*m))
    direct = torch.diag_embed(g.diagonal(dim1=1,dim2=2))
    out[:,:m,m:] = direct
    out[:,m:,:m] = g-direct
    return out


@torch.no_grad()
def run(h,k,observe):
    record,times=[],[]
    def watch(v):
        record.append(v.square().clamp(0.,PM).float())
        times.append(perf_counter()-start)
    solver = reference(watch if observe else None)
    start = perf_counter()
    y = solver(adjacency(h),NOISE,PM,100,1.5,50,ss_param=1.,bcd_iters=k,admm_iters=30)
    end = perf_counter()-start
    if not observe:
        return y,end
    assert torch.equal(y,record[-1])
    # Float32 output representation of 1 mW slightly exceeds the mathematical box.
    x = torch.stack(record,1).double().numpy()/PM
    assert x.max()<=1+6e-8 and x.min()>=0
    return np.minimum(x,1.),np.asarray(times),end,float(np.maximum(x-1.,0.).max())


def check():
    h,_=panel("valid")
    h=h[:BLOCK]
    path,_,seconds,err=run(h,2,True)
    for i in (1,2):
        native,_=run(h,i,False)
        np.testing.assert_array_equal(path[:,i-1],np.minimum(native.double().numpy()/PM,1.))
    a = adjacency(h)
    gain = a[:,:100,100:] + a[:,100:,:100].transpose(1,2)
    np.testing.assert_allclose(gain.numpy().transpose(0,2,1)*PM/NOISE,h,atol=1e-14)
    np.testing.assert_allclose(score(h,path)[:,:,0],
        np.stack([np.log2(1+h.diagonal(axis1=1,axis2=2)*v/
              (1+np.einsum("bij,bj->bi",h,v)-h.diagonal(axis1=1,axis2=2)*v)).mean(1)
                  for v in path.transpose(1,0,2)],1),rtol=1e-9)
    return dict(valid_n=len(h),two_iterations_s=seconds,max_float_box_roundoff=err)


def worker(chunk):
    i,h=chunk
    path=OUT/"parts"/f"admm_{i}.npz"
    if not path.exists():
        x,t,seconds,err=run(h,N,True)
        np.savez_compressed(path,x=x,t=t,seconds=seconds,err=err,script=sha(__file__))
    with np.load(path) as data:
        assert data["script"].item()==sha(__file__)
        return i,data["x"],data["t"],float(data["seconds"]),float(data["err"])


if __name__=="__main__":
    torch.set_num_threads(1)
    (OUT/"parts").mkdir(parents=True,exist_ok=True)
    gate=check()
    print("gate",gate,flush=True)
    assert gate["two_iterations_s"]<5.
    h,_=panel("fresh")
    clock=perf_counter()
    output={}
    with ProcessPoolExecutor(JOBS) as pool:
        for i,x,t,s,e in pool.map(worker,[(i,h[i:i+BLOCK]) for i in range(0,len(h),BLOCK)]):
            output[i]=(x,t,s,e)
            if len(output)%8==0:
                print("completed",len(output)*BLOCK,"seconds",perf_counter()-clock,flush=True)
    x,t,s,e=zip(*(output[i] for i in sorted(output)))
    path=np.concatenate(x)
    cold=np.full((len(h),1,100),.25)
    values=score(h,np.concatenate([cold,path],1))
    meta=dict(revision=REV,sources=SOURCES,gate=gate,jobs=JOBS,batch=BLOCK,wall=perf_counter()-clock,
              sum_seconds=sum(s),box_roundoff=max(e),bcd=N,admm=30,bisect=40)
    write("admm",dict(values=values,power=path,time=np.stack(t)),meta,__file__)
    print(json.dumps(meta))

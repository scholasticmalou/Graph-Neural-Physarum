"""CPU cost spot check: eight common feasible cases, not the GPU numbers of Table III."""
import json
from time import perf_counter

import numpy as np
import torch

from experiments.coordination.wireless_external import OUT,ORIGIN,panel,sha
from experiments.coordination.wireless_admm import reference,adjacency,NOISE,PM
from experiments.coordination.wireless_pinet import Predictor,geometry,project,rates
from experiments.coordination.delayed import run


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    h,y=panel("fresh")
    ids=np.flatnonzero(y)[:8]
    batch=torch.from_numpy(h[ids])
    x=torch.ones((len(ids),100),dtype=batch.dtype)
    weight=ORIGIN/"distributed/credit_0/last.pt"
    key="distributed/credit_0/last.pt"
    assert sha(weight)==json.loads((ORIGIN/"held/lock.json").read_text())["hashes"][key]
    from experiments.coordination.policy_c3 import Coordinator
    net=Coordinator().double()
    net.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True)["model"])
    net.eval()
    predictor=Predictor().double()
    predictor.load_state_dict(torch.load(OUT/"projection_0.pt",weights_only=True))
    predictor.eval()
    baseline=reference()
    def wmmse():
        out=baseline(adjacency(batch.numpy()),NOISE,PM,100,1.5,50,ss_param=1.,
                     bcd_iters=15,admm_iters=30)
        return rates(batch,(out.double()/PM).clamp(0,1))
    def pi():
        return rates(batch,project(predictor(batch),*geometry(batch))[0])
    def d3():
        return run(batch,x,"relay",net)[:,-1]
    samples={}
    with np.load(OUT/"evaluation.npz") as archive:
        for name,fn in [("relay0",d3),("qp_0",pi),("admm",wmmse)]:
            trials=[]
            for repeat in range(4):
                start=perf_counter()
                last=fn()
                duration=perf_counter()-start
                np.testing.assert_allclose(last.mean(1).numpy(),archive[name][ids,-1 if name!="admm" else 15,0],
                                           rtol=1.e-7,atol=1.e-8)
                if repeat:
                    trials.append(duration)
            samples[name]=dict(seconds=trials,ms_per_graph=float(np.median(trials)*1000/len(ids)))
            print(name,samples[name],flush=True)
    (OUT/"cpu.json").write_text(json.dumps(dict(script=sha(__file__),ids=ids.tolist(),
                device="cpu",threads=1,samples=samples,driver=sha(weight)),indent=2))


if __name__=="__main__":
    main()

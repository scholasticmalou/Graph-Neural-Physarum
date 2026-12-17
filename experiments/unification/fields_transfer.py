"""Re-use U8's original functional definitions and all three frozen transfer panels."""
from fields_eval import seal, load
from fields_core import *
import goal_transfer as test

OUT=HERE/"transfer"


def run(task):
    test.ARMS=COORDINATES
    test.OUT=OUT
    test.load=load
    key,h=test.job(task)
    with np.load(OUT/f"{key}.npz") as a,np.load(U8/f"transfer/{key}.npz") as b:
        for seed in (0,1):
            for k in ("m","x","j"):
                np.testing.assert_allclose(a[f"separate{seed}/{k}"],b[f"early{seed}/{k}"],rtol=1e-8,atol=1e-9)
    return key,h


if __name__=="__main__":
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    lock=[*seal(),digest(Path(__file__))]
    matrix=[("elec",(n,g,m)) for n in (24,64) for g in (.5,1.5) for m in ("D","N","M")]
    matrix+=[("water",(n,h)) for n in (22,42) for h in (100,85)]
    matrix+=[("heat",parts) for parts in test.thermal_inputs()]
    tasks=[(i,f,p,lock) for i,(f,p) in enumerate(matrix) if f!="elec" or p[-1]=="M"]
    with ProcessPoolExecutor(8) as pool:
        files=dict(pool.map(run,tasks))
    assert len(files)==200 and lock==[*seal(),digest(Path(__file__))]
    save(OUT/"complete.json",dict(lock=lock,files=files))
    print("PASS",digest(OUT/"complete.json"))

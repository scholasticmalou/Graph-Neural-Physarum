"""Apply the pinned author's PiNet projection to both frozen wireless predictors."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.coordination.wireless_external import OUT, panel, score, sha
from experiments.coordination.wireless_pinet import Predictor, geometry

ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/"archive/genfp_external_release_20261217"


@torch.no_grad()
def run(base):
    torch.set_num_threads(1)
    author=json.loads((ROOT/"results/GENFP_BASELINE_NATIVE_2026-12-14.json").read_bytes())["sources"]["pinet"]
    assert author["commit"]=="f258b3d5e1b2f3732eea2d198627693b5c2ca22b"
    files={f:h for f,h in author["sha256"].items() if f.startswith("src/pinet/") and f.endswith(".py")}
    assert len(files)==19
    for path,expected in files.items():
        assert sha(base/path)==expected,path
    sys.path.insert(0,str(base/"src"))
    import jax
    import jax.numpy as jnp
    from pinet import AffineInequalityConstraint,BoxConstraint,BoxConstraintSpecification,Project,ProjectionInstance
    jax.config.update("jax_enable_x64",True)
    h,mask=panel("fresh")
    h=h[mask]
    assert h.shape==(231,100,100)
    data=torch.from_numpy(h)
    c,b=geometry(data)
    # Interference constraints Kp >= u, then the power box; matrix differs per instance.
    cmat=jnp.asarray(c[:,:50].numpy())
    rhs=jnp.asarray(b[:,:50,None].numpy())
    ineq=AffineInequalityConstraint(c_mat=cmat,lb=rhs,ub=jnp.full_like(rhs,jnp.inf))
    box=BoxConstraint(box_spec=BoxConstraintSpecification(
        mask=jnp.ones(100,dtype=bool),lb=jnp.zeros((1,100,1)),ub=jnp.ones((1,100,1))))
    solver=Project(ineq_constraint=ineq,box_constraint=box)
    lock=json.loads((OUT/"manifest.json").read_bytes())["files"]
    assert sha(OUT/"projection.npz")==lock["projection.npz"]
    outputs={}
    log=[]
    with np.load(OUT/"projection.npz") as old:
        np.testing.assert_array_equal(old["ids"],np.flatnonzero(mask))
        for seed in (0,1):
            file=OUT/f"projection_{seed}.pt"
            assert sha(file)==lock[file.name]
            model=Predictor().double().eval()
            model.load_state_dict(torch.load(file,map_location="cpu",weights_only=True),strict=True)
            z=model(data).numpy()
            np.testing.assert_array_equal(z,old[f"raw_{seed}"])
            for k in (100,400):
                out=solver.call(y_raw=ProjectionInstance(x=jnp.asarray(z[:,:,None])),
                                n_iter=k,n_iter_bwd=k,sigma=1.,omega=1.7,fpi=True)[0]
                p=np.asarray(out.x[:,:,0])
                assert p.shape==z.shape and np.isfinite(p).all()
                valid=(p.min(1)>=-1.e-10)&(p.max(1)<=1+1.e-10)
                r=score(h,p[:,None].clip(0,1))[:,0]
                prev=old[f"{k}_{seed}"]
                other=(prev.min(1)>=-1.e-10)&(prev.max(1)<=1+1.e-10)
                good=valid&(r[:,2]<=1.e-8)
                old_ok=other&(score(h,prev[:,None].clip(0,1))[:,0,2]<=1.e-8)
                diff=float(abs(prev-p).max())
                outputs[f"{k}_{seed}"]=p
                log.append(dict(seed=seed,iterations=k,weight=sha(file),max_difference=diff,
                                box=int(valid.sum()),delivered=int(good.sum()),
                                changed=int((old_ok!=good).sum()),cases=len(z)))
                print(k,seed,log[-1],flush=True)
    DEST.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(DEST/"projected.npz",**outputs)
    record=dict(script=sha(__file__),source=author["commit"],checked=files,jax=jax.__version__,
                solver="pinet.Project",outputs=sha(DEST/"projected.npz"),results=log)
    (DEST/"projection.json").write_text(json.dumps(record,indent=2,allow_nan=False))


if __name__=="__main__":
    assert __debug__
    run(Path(sys.argv[1]))

"""Read-only consistency check of the input geometry; never propose a new allocation."""
from pathlib import Path
from hashlib import sha256
import json
import sys

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from experiments.extensions.microvascular import microvascular_physics as physics


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    assert __debug__
    source=HERE/"fadu_input.npz"
    intake=json.loads((HERE/"intake.json").read_bytes())
    assert digest(source)==intake["derived"][source.name]
    row,=[r for r in intake["micro"] if r["cluster"]=="fadu"]
    assert row["sha256"]=="cc71e97cda3f6f4e8a0c6ffc80e2c7e5cde7de02a8cd5641c6b15f971f38440f"
    with np.load(source,allow_pickle=False) as data:
        nodes,edges,bc=(data[k] for k in ("nodes","edges","boundary"))
    n,m=len(nodes),len(edges)
    idx={int(k):i for i,k in enumerate(nodes[:,0])}
    u,v=np.array([[idx[int(k)] for k in e] for e in edges[:,:2]]).T
    xyz=nodes[:,1:]
    length=np.linalg.norm(xyz[u]-xyz[v],axis=1)
    diameter,reference,hd=edges[:,2:5].T
    assert (n,m,len(bc))==(533,582,74)
    assert (length>=1).all() and (hd>=0).all() and (hd<=.75).all() and np.all(edges[:,6]==5)
    assert np.allclose(length,edges[:,5],rtol=1.e-12,atol=1.e-12)
    fixed=np.zeros(n,dtype=bool)
    p=np.zeros(n)
    flow=np.zeros(n)
    for k,typ,value in bc:
        i=idx[int(k)]
        if typ==0:
            fixed[i],p[i]=True,value
        elif typ==2:
            flow[i]=value
        else:
            raise ValueError("Not a supported fixed-state boundary")
    assert fixed.sum()==1
    targets=(diameter<=10.) & (abs(reference)>=.2)
    floor=.5*abs(reference)*targets
    volume=np.pi/4*(diameter**2*length).sum()
    def b(z):
        return torch.as_tensor(np.array(z))[None]
    batch=physics.MicrovascularBatch(coords=b(xyz),edge_index=b(np.stack((u,v))),lengths=b(length),
            node_mask=b(np.ones(n,bool)),edge_mask=b(np.ones(m,bool)),fixed_mask=b(fixed),
            bc_pressure=b(p),node_inflow=b(flow),hematocrit=b(hd),capillary_mask=b(targets),
            q_min_capillary=b(floor),d_init=b(diameter),budget=b(volume))
    co=batch.coordinates()
    co.require_feasible(co.to_shares(batch.d_init))
    sol=physics.solve_microvascular_flow(batch.d_init,batch)
    q=sol["Q"][0].numpy()
    pressure=sol["P"][0].numpy()
    k=sol["G"][0].numpy()
    assert np.isfinite(k).all() and (k>0).all()
    # Independent incidence assembly, elimination of the fixed node, and sparse solve.
    ids=np.arange(m)
    A=sparse.csr_matrix((np.r_[np.ones(m),-np.ones(m)],(np.r_[ids,ids],np.r_[u,v])),shape=(m,n))
    free=~fixed
    R=A.T@sparse.diags(k)@A
    other=p.copy()
    other[free]=spsolve(R[free,:][:,free],(flow-R@p)[free])
    q2=k*(A@other)
    def norm(z):
        return float(np.max(abs(z)))
    err=norm(q-q2)
    mass=norm((A.T@q-flow)[free])
    anchor=norm((pressure-p)[fixed])
    out=HERE/"fadu"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/"original_only.npz",q=q,p=pressure,q2=q2,source_flow=reference,
                        targets=targets,hd=hd)
    record=dict(script=digest(Path(__file__)),physics=digest(Path(physics.__file__)),
         inputs=digest(source),raw=digest(out/"original_only.npz"),nodes=n,segments=m,
         pressure_anchors=int(fixed.sum()),targets=int(targets.sum()),hd_zero=int((hd==0.).sum()),
         max_mass=mass,max_fixed=anchor,max_sparse_flow=err,source_l2=float(np.linalg.norm(q-reference)/
         np.linalg.norm(reference)),source_max=norm(q-reference),sign_disagreement=int((q*reference<0).sum()),
         target_sign_disagreement=int(((q*reference<0)&targets).sum()),
         target_below_half=int((abs(q)+1.e-6<floor).sum()),material_volume_um3=float(volume),
         numerics_pass=bool(mass<=1.e-8 and anchor<=1.e-8 and err<=1.e-7))
    (out/"report.json").write_text(json.dumps(record,indent=2,allow_nan=False))
    print(json.dumps(record))


if __name__=="__main__":
    torch.set_num_threads(1)
    main()

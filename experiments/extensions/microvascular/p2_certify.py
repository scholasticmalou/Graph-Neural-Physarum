"""Check saved transfers by independently reconstructing the physical equations, no new decisions."""
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import json
import sys

from p2_assess import (ROOT, BASE, REAL, TAGS, SPLITS, EVENTS, DIR, original, SEEDS,
                        sha, read, save, old, physics, sample_keys, signature)
from p2_policy import TOL

def validate(packet,g,occ,side,meta):
    def tensor(key):
        return torch.from_numpy(packet[("" if side=="real" else side+"_")+key])
    x,p,q,conductance,cost,power,beta,short,targets=map(tensor,
        ("x","P","Q","G","obj","power","beta","cap_deficit","tgt"))
    c=g.coordinates()
    assert x.size(0)==16 and x.size(1)==g.batch_size
    torch.testing.assert_close(x[0],old.start(g),rtol=0,atol=1e-12)
    assert torch.equal(targets,g.capillary_mask&g.edge_mask)
    for row in x:
        c.require_feasible(row)
    native=torch.stack([c.to_native(v) for v in x])
    if occ is not None:
        native=torch.where(occ,(native*.05).clamp_min(1.5),native)
    law,_=physics.conductance_nl_min_mmhg(native,g.lengths,g.hematocrit,g.edge_mask,in_vivo=g.in_vivo)
    torch.testing.assert_close(law,conductance,rtol=1e-10,atol=1e-11)
    u,v=(ij[None].expand(16,-1,-1) for ij in g.edge_index.unbind(1))
    dp=p.gather(2,u)-p.gather(2,v)
    torch.testing.assert_close(q,dp*law,rtol=1e-10,atol=1e-11)
    net=torch.zeros_like(p).scatter_add(2,u,q).scatter_add(2,v,-q)
    fixed=g.fixed_mask.clone()
    if side in ("N","M"):
        fixed[:,1:]=False
        if side=="M":
            fixed[:,3]=True
        injection=net[0].masked_fill(~g.fixed_mask,0.)
    else:
        injection=g.node_inflow
    torch.testing.assert_close(p[:,fixed],g.bc_pressure[fixed].expand(16,-1),rtol=1e-10,atol=1e-9)
    err=(net-injection).masked_fill(fixed[None],0.).abs().max()
    assert err<1.e-7
    f=net.masked_fill(~fixed[None],0.)
    b=2*(torch.minimum(f.relu().sum(2),(-f).relu().sum(2))/net.relu().sum(2))-1
    torch.testing.assert_close(b,beta,rtol=0,atol=1e-9)
    demand=g.q_min_capillary-q.abs()
    torch.testing.assert_close(demand.relu().masked_fill(~targets[None],0.),short)
    physical=(p*net).sum(2)*physics.POWER_NW_PER_NL_MMHG_MIN
    torch.testing.assert_close(physical,power,rtol=1e-9,atol=1e-9)
    d=demand/g.q_min_capillary.clamp_min(.1)
    rawpen=(.05*torch.logaddexp(torch.zeros_like(d),d/.05)).square().masked_fill(~targets[None],0.).sum(2)
    torch.testing.assert_close(power+500*rawpen,cost,atol=1e-6,rtol=1e-9)
    assert meta["calls"]["systems"]==16*g.batch_size
    return float(err)


def audit(real):
    if real:
        src=ROOT/"anatomy.json"
        d=ROOT/"anatomy"
    else:
        src=ROOT/"synthetic.json"
        d=DIR
    manifest=read(src)
    assert manifest["signature"]==signature()
    pack=old.archive()
    if real:
        assert len(manifest["files"])==10
        g=original.feasible_anatomy(physics.MicrovascularBatch(**pack["real_holdout_secomb"]))
        assert manifest["alignment"]["fingerprint"]==old.sha256_tensors({"x":old.start(g)})
    else:
        assert len(manifest["files"])==124 and sha(ROOT/"unit.json")==manifest["unit"]
        used=set()
        inputs={}
        for part in ("train_64","val_20",*SPLITS):
            g=old.data(pack,part)
            keys=sample_keys(g)
            assert keys==manifest["setup"][part]["keys"] and not used.intersection(keys)
            used.update(keys)
            inputs[part]=(g,None)
        for part in EVENTS:
            key=part.removeprefix("event_")
            cases=pack["thrombosis_events"][key]
            assert cases==manifest["setup"][part]["events"]
            inputs[part]=original.damaged(inputs[key][0],cases)
    n=Counter()
    mass=0.
    count=Counter()
    for f,h in manifest["files"].items():
        path=d/f
        assert sha(path)==h
        with np.load(path) as z:
            info=json.loads(str(z["meta"]))
            assert info["signature"]==manifest["signature"]
            arm,s=info["label"],info["seed"]
            label=arm.removesuffix("_off")
            if label not in ("O","legacy"):
                assert info["state"]==read(ROOT/(label+str(s))/"done.json")["state"]
            if real:
                assert arm in REAL and s in SEEDS
                mass=max(mass,validate(z,g,None,"real",info["cost"]))
                n["real"]+=1
                count[arm]+=1
                continue
            part=info["split"]
            g,occ=inputs[part]
            assert info["keys"]==manifest["setup"][part]["keys"]
            sides=("D",) if occ is not None else (("D","N") if arm.endswith("_off") else ("D","N","M"))
            for side in sides:
                mass=max(mass,validate(z,g,occ,side,info[side]))
                n[part+"_"+side]+=g.batch_size
                count[arm]+=g.batch_size
                if side!="D":
                    np.testing.assert_allclose(z["D_Q"][0],z[side+"_Q"][0],atol=1e-8,rtol=1e-8)
            if occ is None:
                for side in ("D","N"):
                    assert (z[side+"_cross_power"]*z[side+"_power"][1]/z["D_power"][0]**2>=1-1e-8).all()
    out=dict(source=sha(src),script=sha(Path(__file__)),counts=n,arms=count,max_mass_error=mass,
             trajectories=sum(n.values()),states=sum(n.values())*16)
    save(ROOT/("real_verified.json" if real else "verified.json"),out)
    print(out)


if __name__=="__main__":
    torch.set_num_threads(1)
    assert sys.argv[1] in ("real","synthetic")
    audit(sys.argv[1]=="real")

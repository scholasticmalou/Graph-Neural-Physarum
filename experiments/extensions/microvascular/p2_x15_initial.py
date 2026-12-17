"""Post hoc T1 attribution on stored initial states only. No rollout or solve."""
import csv
from p2_x15_model import ROOT, prev, np, torch, read, sha, ops
from p2_x12_data import PH, panel, bundle

release=ROOT/"release"
assert sha(release/"complete.json")=="a49bec44e26479cd64eccffb203f566e9acc32cf687605a500e52c9cedce8044"
index=read(release/"complete.json")
records=[]
torch.set_num_threads(1)
with ops.count() as costs:
    for batch in prev.TAGS:
        table,meta=bundle(batch) if isinstance(batch,int) else panel(batch)
        g=table["D"]
        co=g.coordinates()
        assert not g.node_inflow.any()
        em=g.edge_mask
        for seed in ("0","1"):
            tag="radius"+seed
            prefix=f"{batch}_D"
            receipt=release/(tag+".json")
            assert sha(receipt)==index["jobs"][tag]
            data=ROOT/"fields"/tag/(prefix+".npz")
            field=read(receipt)["fields"][prefix]
            assert sha(data)==field["raw"] and field["history"]==meta["keys"]
            with np.load(data) as raw:
                sample=lambda key:torch.from_numpy(raw[key][0])
                x,G,q=map(sample,("x","G","Q"))
                kappa=PH.effective_conductance_elasticity(co.to_native(x),g.hematocrit,in_vivo=g.in_vivo)
                torch.testing.assert_close(ops.nominal(g,co,x),G,rtol=1.e-10,atol=1.e-11)
                e=q.square()/G.masked_fill(~em,1.)
                torch.testing.assert_close(e.sum(1)*ops.POWER,sample("power"),rtol=1.e-9,atol=1.e-10)
                weight=e/e.sum(1,keepdim=True)
                x1=torch.from_numpy(raw["x"][1])
                fields={k:sample(k) for k in ("source","full","original","proposal")}
                fields["applied"]=x1
                per={}
                for k,u in fields.items():
                    delta=u-x
                    # Old feasible pressure and flow give bounds on the endpoint.
                    conduct=ops.nominal(g,co,u).masked_fill(~em,1.)
                    per[k+"_lower"]=(weight*G/conduct).sum(1).reciprocal()-1.
                    per[k+"_upper"]=(weight*conduct/G.masked_fill(~em,1.)).sum(1)-1.
                    slope=(weight*kappa*delta/x.masked_fill(~em,1.)).sum(1)
                    eps=1.e-5
                    # At fixed boundary potentials, equilibrium variations of
                    # free nodal pressures cancel in the first variation.
                    diff=ops.nominal(g,co,x+eps*delta)-ops.nominal(g,co,x-eps*delta)
                    fd=(weight*diff/G.masked_fill(~em,1.)).sum(1)/(2*eps)
                    torch.testing.assert_close(fd,slope,atol=1.e-8,rtol=1.e-6)
                    per[k]=slope
                    per[k+"_fd_error"]=(fd-slope).abs()
                torch.testing.assert_close(per["applied"],per["proposal"]*sample("alpha"),atol=1.e-11,rtol=0.)
                g1=torch.from_numpy(raw["G"][1]).masked_fill(~em,1.)
                lower=(weight*G/g1).sum(1).reciprocal()-1.
                upper=(weight*g1/G.masked_fill(~em,1.)).sum(1)-1.
                actual=torch.from_numpy(raw["power"][1])/sample("power")-1.
                torch.testing.assert_close(per["applied_lower"],lower,atol=1.e-10,rtol=1.e-9)
                torch.testing.assert_close(per["applied_upper"],upper,atol=1.e-10,rtol=1.e-9)
                assert (lower<=actual+1.e-8).all() and (upper>=actual-1.e-8).all()
                for i,gid in enumerate(meta["keys"]):
                    records.append(dict(batch=batch,seed=seed,graph=gid,j=i,alpha=raw["alpha"][0,i],
                        lower=float(lower[i]),upper=float(upper[i]),actual=float(actual[i]),
                        ok=int(raw["ok"][1,i]),**{k:float(z[i]) for k,z in per.items()}))
assert costs["equilibria"]==costs["adjoints"]==0
file=ROOT/"GENFP_MICRO_RADIUS_2026-12-15_DIRECTION.csv"
with file.open("w",encoding="utf8",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(records)
print(len(records),sha(file),dict(costs))

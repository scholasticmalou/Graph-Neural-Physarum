"""Initial directional attribution on the stored D states. Does not run policies or solves."""
import csv
from p2_x17_eval import ROOT,OUT,FULL,TRAIN,contract,torch,np,ops,read,sha,prev
from p2_x12_data import PH,panel,bundle

manifest=read(OUT/"complete.json")
assert manifest["lock"]==contract()
torch.set_num_threads(1)
rows=[]
with ops.count() as cost:
    for tag in prev.TAGS:
        group,details=bundle(tag) if isinstance(tag,int) else panel(tag)
        g=group["D"]
        assert not g.node_inflow.any()
        co=g.coordinates()
        for seed in ("0","1"):
            key="price"+seed+("_D" if tag==300 else "_small")
            prefix=f"{tag}_D"
            meta=OUT/(key+".json")
            assert sha(meta)==manifest["jobs"][key]
            r=read(meta)["fields"][prefix]
            file=FULL/(key+"_"+prefix+".npz")
            assert sha(file)==r["raw"] and r["history"]==details["keys"]
            with np.load(file) as z:
                point=lambda n:torch.from_numpy(z[n][0])
                x,G,Q,s,f,y,theta,alpha=[point(n) for n in (
                    "x","G","Q","source","full","proposal","theta","alpha")]
                change=point("change")
                weight=Q.square()/G.masked_fill(~g.edge_mask,1.)
                k=PH.effective_conductance_elasticity(co.to_native(x),g.hematocrit,in_vivo=g.in_vivo)
                factor=weight*k/x.masked_fill(~g.edge_mask,1.)/weight.sum(1,True)
                slope=lambda t:(factor*(t-x)).sum(1)
                proposal=slope(y)
                mix=slope(s+theta[:,None]*(f-s))
                torch.testing.assert_close(mix,slope(s)+theta*(slope(f)-slope(s)),atol=1.e-10,rtol=0.)
                torch.testing.assert_close(slope(torch.from_numpy(z["x"][1])),alpha*proposal,atol=1.e-10,rtol=0.)
                for j,graph in enumerate(details["keys"]):
                    rows.append(dict(batch=tag,seed=seed,j=j,graph=graph,theta=float(theta[j]),alpha=float(alpha[j]),
                      source=float(slope(s)[j]),full=float(slope(f)[j]),uniform=float(mix[j]),
                      proposal=float(proposal[j]),placement=float((proposal-mix)[j]),
                      applied=float((alpha*proposal)[j]),actual=float(z["power"][1,j]/z["power"][0,j]-1),
                      ok=int(z["ok"][1,j]),head_abs=float(change[j].abs().amax())))
assert len(rows)==224 and not cost["adjoints"] and not cost["equilibria"]
file=ROOT/"GENFP_MICRO_ONE_PRICE_2026-12-15_INITIAL.csv"
with file.open("w",encoding="utf8",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
print(sha(file),dict(cost))

"""Offline D only. Fixed executed fraction, frozen ranking, no hydrodynamic solves."""
import csv
from p2_x19_eval import ROOT,OUT,FULL,TRAIN,prev,read,sha,ops,torch,np,old,contract
from p2_x12_data import bundle,panel
from p2_x19_model import JOBS,Price


def main():
    torch.set_num_threads(1)
    assert sha(OUT/"complete.json")=="379ac0ee4b0c7679a4366af36af4783e348a80ce96b7fb4320e3e850ca56e0a0"
    manifest=read(OUT/"complete.json")
    assert contract()==manifest["lock"]
    bounds=read(TRAIN/"bounds.json")
    assert bounds["seal"]==manifest["lock"]["seal"]
    rows=[]
    with torch.no_grad(),ops.count() as count:
        for tag in prev.TAGS:
            table,info=bundle(tag) if isinstance(tag,int) else panel(tag)
            g=table["D"]
            assert not g.node_inflow.any()
            co=g.coordinates()
            for arm,seed in JOBS:
                name=f"{arm}{seed}"
                job=name+("_D" if tag==300 else "_small")
                prefix=f"{tag}_D"
                receipt=OUT/(job+".json")
                assert sha(receipt)==manifest["jobs"][job]
                meta=read(receipt)["fields"][prefix]
                path=FULL/(job+"_"+prefix+".npz")
                assert sha(path)==meta["raw"] and info["keys"]==meta["history"]
                with np.load(path) as z:
                    x,G,Q,s,f,q,mu,alpha,prop,shift=(torch.from_numpy(z[k][0]) for k in
                        ("x","G","Q","source","full","raw","mu","alpha","proposal","shift"))
                    measured=torch.from_numpy(z["power"][1]/z["power"][0]-1.)
                torch.testing.assert_close(ops.nominal(g,co,x),G,atol=1.e-10,rtol=1.e-9)
                G=G.masked_fill(~g.edge_mask,1.)
                w=Q.square()/G
                w=w/w.sum(1,True)
                limit=bounds["jobs"][name]["maximum"]
                assert (shift<=limit+1.e-10).all()
                at_upper=Price.apply(s,f,q+(limit-mu)[:,None])[0]
                at90=old.settle(s,f,q,torch.full_like(mu,.9))
                results=dict(shift=shift,alpha=alpha,actual=measured)
                for code,y in (("executed",prop),("upper_shift",at_upper),("quota90",at90)):
                    fraction=ops.tv(y,s)/ops.tv(f,s)
                    if code=="quota90":
                        torch.testing.assert_close(fraction,torch.full_like(mu,.9),rtol=0,atol=1.e-9)
                    p=x+alpha[:,None]*(y-x)
                    co.require_feasible(p)
                    ratio=ops.nominal(g,co,p).masked_fill(~g.edge_mask,1.)/G
                    lower=(w/ratio).sum(1).reciprocal()-1.
                    upper=(w*ratio).sum(1)-1.
                    assert (lower<=upper+1.e-12).all()
                    if code=="executed":
                        assert (lower<=measured+1.e-9).all() and (measured<=upper+1.e-9).all()
                    results.update({code+"_theta":fraction,code+"_lower":lower,
                                    code+"_upper":upper,code+"_tv":ops.tv(x,p)})
                for j,graph in enumerate(info["keys"]):
                    rows.append(dict(arm=arm,seed=seed,batch=tag,graph=graph,j=j,limit=limit,
                                     **{k:float(v[j]) for k,v in results.items()}))
    assert len(rows)==448 and not count["all_systems"] and not count["adjoints"]
    path=ROOT/"GENFP_MICRO_SHARED_SHIFT_2026-12-15_CERTIFICATE.csv"
    with path.open("w",encoding="utf8",newline="") as fp:
        out=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    print(len(rows),sha(path),dict(count))


if __name__=="__main__":
    main()

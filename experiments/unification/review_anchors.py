"""Join by graph and physical condition. No reusing a favorable seed or a best step."""
from review_drive import sha, read, BASE, HERE, boot
import numpy as np
import pandas as pd

ROOT=BASE/"archive/genfp_anchors_20261216"
U3=BASE/"archive/genfp_common_20261216"
OUT=ROOT/"report"


def water(d):
    proof=read(ROOT/"proof.json")
    for i,h in enumerate(proof["inputs"]):
        assert sha(ROOT/f"paired/probe{i}/e24.pt")==h
    assert proof["raw"]==sha(ROOT/"w1.npz")
    for name,h in proof["code"].items():
        assert sha(ROOT/name)==h==sha((BASE/"src" if name.startswith("genfp") else HERE)/name)
    rows=[]
    with np.load(ROOT/"w1.npz") as pack:
        for k,info in proof["ledger"].items():
            file,seed=k.split("/")
            q=d[(d.file==file)&(d.seed==int(seed))].sort_values("i").copy()
            assert len(q)==16 and info["offline"]["total_batch_scenarios"]==256
            with np.load(U3/"output"/(file+".npz")) as old:
                for kk,t in (("H","p"),("Q","q"),("diss_kw","j"),("x","x")):
                    np.testing.assert_array_equal(pack[k+"/"+kk][0],old[f"local{seed}/{t}"][0])
            st=pack[k+"/min_head"]>=30-1.e-4
            q["w1_final"]=st[-1]
            q["w1_holds"]=st.any(0)&~(st[:-1]&~st[1:]).any(0)
            q["w1_cost"]=pack[k+"/diss_kw"][-1]
            q["w1_wins"]=q.w1_final&(q.w1_cost<q.before*(1-1e-8))
            q["w1_tv"]=.5*np.abs(np.diff(pack[k+"/x"],axis=0)).sum((0,2))
            q["w1_first"]=np.where(st.any(0),st.argmax(0),16)
            q["w1_gap"]=pack[k+"/min_head"][-1]-30.
            rows.append(q)
    j=pd.concat(rows,ignore_index=True)
    j["group"]=j.n
    j.to_csv(OUT/"water.csv",index=False)
    stats=[]
    for key,sub in j.groupby("label"):
        for scale in (22,42,0):
            q=sub[sub.n==scale] if scale else sub
            r=q[(q["last"]==1)&q.w1_final]
            delta=100*np.expm1(boot(r,np.log(r.power/r.w1_cost)))
            stats.append(dict(label=key,n=scale,samples=len(q),base=q.start.sum(),w1=q.w1_wins.sum(),
                 w1_held=q.w1_holds.sum(),wins=q.joint.sum(),valid=len(r),better=(r.power<r.w1_cost).sum(),
                 model_kw=r.power.mean(),w1_kw=r.w1_cost.mean(),delta=delta[0],lo=delta[1],hi=delta[2],
                 tv_ratio=np.mean(r.move/r.w1_tv)))
    out=pd.DataFrame(stats)
    out.to_csv(OUT/"water_compare.csv",index=False)
    print(out.round(3).to_string(index=False))


def thermal(d):
    cases=pd.read_csv(BASE/"results/GENFP_THERMAL_CONFLICT_2026-12-16_CASES.csv")
    d=d.copy()
    d["name"]=d.graph+"_"+d.label
    z=d.merge(cases[["name","eligible","paired","initial_J","node","safe_gain"]],on="name",validate="many_to_one")
    assert len(z)==384 and (z.start==z.eligible).all() and np.allclose(z.before,z.initial_J,atol=1e-9,rtol=0)
    z["gain"]=z.before-z.power
    z.to_csv(OUT/"heat.csv",index=False)
    print(z.groupby(["eligible","paired","seed"]).agg(n=("power","size"),held=("held","sum"),
           final=("last","sum"),both=("joint","sum"),cooling=("gain","mean")).round(3))


def direction():
    if not (ROOT/"direction.csv").exists():
        return
    assert sha(ROOT/"direction.csv")=="ca8188a3bda2392710c77713021deaaf83c6b653327d8feac9ae82044bac0d19"
    d=pd.read_csv(ROOT/"direction.csv")
    d["group"]=d.n
    rows=[]
    for (phase,head),g in d.groupby(["phase","head"]):
        selection=(g.local_head>=30.-1.e-4)&(g.w1_head>=30.-1.e-4)
        delta=100*np.expm1(boot(g,np.log(g.local_cost/g.w1_cost),selection))
        rows.append(dict(phase=phase,head=head,n=len(g),common=selection.sum(),
                         better=(selection&(g.local_cost<g.w1_cost)).sum(),delta=delta[0],lo=delta[1],hi=delta[2],
                         local_at=g.local_at.mean(),w1_at=g.w1_at.mean()))
    pd.DataFrame(rows).to_csv(OUT/"direction.csv",index=False)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    z=pd.read_csv(U3/"report/paths.csv",dtype={"states":str})
    water(z[(z.arm=="local")&(z.domain=="water")])
    thermal(z[(z.arm=="local")&(z.domain=="heat")])
    direction()

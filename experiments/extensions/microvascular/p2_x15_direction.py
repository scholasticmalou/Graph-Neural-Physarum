"""Join offline endpoint bounds to the original dose and classify T1 directions."""
from p2_x15_stats import RUN, STEM, ROOT, PREV, csv, sha, read, np
import sys

file=RUN/(STEM+"_DIRECTION.csv")
assert sha(file)=="1bcf4c2037461b6365d0d2ce72fc6be13febc4c6ae997ff29402eba9597932bf"
with file.open(encoding="utf8") as f:
    rows=list(csv.DictReader(f))
outdir=RUN/(sys.argv[1] if len(sys.argv)>1 else "report")
for seed in ("0","1"):
    def first(arm,folder):
        name=folder/"release"/(arm+seed+".npz")
        assert sha(name)==read(name.with_suffix(".json"))["compact"]
        with np.load(name) as z:
            return {k.split("/")[0]:z[k][0] for k in z.files if k.endswith("_D/theta")}
    theta=first("radius",RUN)
    for arm,folder in [("fixed",RUN),("ratio10",RUN),("constant",PREV),("state",PREV),
                       ("l_path",ROOT/"archive/micro_dual_path_20261215")]:
        other=first(arm,folder)
        for key,v in theta.items():
            np.testing.assert_allclose(other[key],v,atol=1.e-11,rtol=0)
    for r in rows:
        if r["seed"]!=seed:
            continue
        s,f=float(r["source"]),float(r["full"])
        assert s>0>f
        t=theta[r["batch"]+"_D"][int(r["j"])]
        uniform=s+t*(f-s)
        assert abs(uniform)>1.e-10 and (uniform<0)==(t>s/(s-f))
        r.update(panel="legacy" if not r["batch"].isdigit() else r["batch"],
                 theta=t,threshold=s/(s-f),uniform=uniform,failed=int(float(r["actual"])>=-1.e-8))
with (outdir/(STEM+"_STAGES.csv")).open("w",encoding="utf8",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
for panel in ("legacy","42","150","300"):
    for failures in (False,True):
        subset=[r for r in rows if r["panel"]==panel and (not failures or r["failed"])]
        print(panel,len(subset),*[sum(float(r[k])<0 for r in subset)
                     for k in ("source","full","uniform","original","proposal")])

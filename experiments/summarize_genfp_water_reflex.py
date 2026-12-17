"""Paired reflex vs archived A2, same topology clusters as A2."""
from collections import defaultdict
from pathlib import Path
import json

from summarize_genfp_water_a2 import comparison
from summarize_genfp_water_a3 import nominal
from summarize_genfp_water_d2 import digest, measure, metric, read


def summarize():
    prior=Path("prior/GENFP_WATER_A2_2026-12-12.json")
    assert digest(prior)=="cc81989181fd1fc7e5028ae05895c851df55992ca8822fdd884587bcac68c1e7"
    old=read(prior)
    by_group=defaultdict(list)
    weights={}
    hashes={}
    tol=read(Path("d2/frozen.json"))["tolerance"]
    for file,sha in old["hashes"].items():
        path=Path("eval")/file
        prev=Path("prior")/path
        assert sha==digest(prev)
        hashes[file]=digest(path)
        prior,now=read(prev),read(path)
        assert all(prior[k]==now[k] for k in ("key","seed","reference"))
        n,h,i=now["key"].split("_")
        seed=now["seed"]
        assert now["weights"]==weights.setdefault(seed,now["weights"])
        for p,c in zip(prior["rows"],now["rows"],strict=True):
            assert (p["pipe"],p["group"])==(c["pipe"],c["group"])
            row={}
            for arm,source in (("switch",p),("reflex",c)):
                for mode in ("keep","reset"):
                    row[arm if mode=="keep" else arm+"_reset"]=measure(source[arm+"_"+mode],mode,int(h),tol)
            assert max(v["initial"] for v in row.values())-min(v["initial"] for v in row.values())<1e-7
            grp=c["group"]
            labels=[grp+"/all"]
            if grp!="maintain":
                labels.append("deficit/all")
            if grp=="recover":
                labels.extend(("recover/"+n+"_"+h,"recover/seed"+str(seed)))
            for label in labels:
                by_group[label].append((n+"_"+i,row))
    assert len(hashes)==160 and len(by_group["recover/all"])==756
    data={}
    for k,rows in by_group.items():
        cell={a:metric([r[a] for _,r in rows]) for a in rows[0][1]}
        if k in old["groups"]:
            assert all(old["groups"][k]["switch"][f]==v for f,v in cell["switch"].items())
        cell["vs_a2"]=comparison(rows,"reflex","switch")
        cell["vs_reset"]=comparison(rows,"reflex","reflex_reset")
        data[k]=cell
    nominal_results=nominal()
    for key,values in nominal_results.items():
        values["a2_vs_base_pct"]=old["nominal"][key]["switch"]["vs_base_pct"]
    return dict(groups=data,nominal=nominal_results,hashes=hashes,weights=weights)


if __name__=="__main__":
    path=Path("GENFP_WATER_REFLEX_2026-12-12.json")
    path.write_text(json.dumps(summarize(),allow_nan=False,indent=2))
    print(digest(path))

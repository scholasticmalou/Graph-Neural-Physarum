"""Exploratory paired transfer diagnostics on held-out graphs, separate from model acceptance."""
from collections import defaultdict
from pathlib import Path
import json

from summarize_closedloop import cluster,read
from summarize_condition import ALL


def group(rows,policies=ALL):
    result={}
    for name in policies:
        items=[]
        for key,loose,strict in rows:
            l,w,ref=loose[name],strict[name],loose["w1"]
            blind=w["blind_path"][-1] <= 1e-4
            items.append((key,dict(ok=l["ok"],diss=l["diss"],obj=l["obj"],
                joint=l["ok"] and w["ok"] and l["obj"] <= 1.02*ref["obj"],
                two_sided=l["ok"] and w["ok"] and not blind and l["diss"] < w["diss"],
                stress_ok=w["ok"],blind=blind,
                loose_pass=l["ok"] and l["obj"]<=1.02*ref["obj"],
                bad_swap=w["ok"] and l["ok"] and l["diss"]>w["diss"]),
                dict(ok=True,diss=w["diss"]),ref))
        rec={k:sum(r[k] for _,r,_,_ in items) for k in
             ("joint","two_sided","stress_ok","blind","loose_pass","bad_swap","ok")}
        rec["versus_w1"]={field:cluster([(k,r,ref) for k,r,_,ref in items],field,log=True)
                          for field in ("obj","diss")}
        rec["versus_tight"]=cluster([(k,r,comp) for k,r,comp,_ in items],"diss",log=True)
        rec["versus_tight_served"]=cluster([(k,r,comp) for k,r,comp,_ in items if r["stress_ok"]],"diss",log=True)
        result[name]=rec
    return result


def summarize(policies=ALL):
    blocks=defaultdict(list)
    for i in range(60,70):
        row=read(Path(f"eval/{i}.json"))
        keys=read(Path("next/seal.json"))[row["split"]]["keys"]
        h=row["head"]
        for s in (0,1):
            for j in range(8):
                key=keys[row["j"]+j]
                def sample(task):
                    return {name:row["outputs"][task][name+str(s)][j] for name in policies}
                for task in ("tight","wide"):
                    for suffix in ("all",f"head{h}",f"seed{s}"):
                        blocks[task+"/"+suffix].append((key,sample("loose"),sample(task)))
    result={k:group(v,policies) for k,v in blocks.items()}
    for part in ("wide/all","wide/head1","tight/head1"):
        for arm,d in result[part].items():
            print(part,arm,d["joint"],d["loose_pass"],d["stress_ok"],d["blind"],
                  round(d["versus_w1"]["obj"]["estimate"],2),round(d["versus_tight"]["estimate"],2))
    Path("pairs.json").write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    summarize()

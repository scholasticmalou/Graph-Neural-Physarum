"""Build compact synthetic P2-G tables without importing a training or simulation module."""
import csv
import json
from pathlib import Path
import shutil
import hashlib
import sys

root,checked,dest=map(Path,sys.argv[1:])
prefix="GENFP_MICRO_GATE_2026-12-15"
dest.mkdir(exist_ok=True)


def write(name,rows):
    with (dest/(prefix+"_"+name+".csv")).open("x",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


data=json.loads((root/"results.json").read_bytes())
audit=json.loads((checked/"checks.json").read_bytes())
assert audit["stats"]==sha(root/"results.json")
for source,doc in ((root,data),(checked,audit)):
    for f,h in doc["files"].items():
        assert sha(source/f)==h
for f in ("curves","pairs","paths","grad","times"):
    shutil.copyfile(root/(f+".csv"),dest/(prefix+"_"+f.upper()+".csv"))
table=[]
for label,vals in data["scores"].items():
    split,side,arm,seed=label.split("/")
    table.append(dict(split=split,side=side,arm=arm,seed=seed,**vals))
write("SCORES",table)
table=[]
for label,vals in data["depth"].items():
    group,condition,arms=label.split("/")
    delta=vals.get("delta")
    for arm in arms.split(","):
        table.append(dict(group=group,condition=condition,arms=arms,arm=arm,n=vals["n"],graphs=vals["graphs"],
              **vals.get(arm,{}),right_vs_left=delta and delta["value"],low=delta and delta["ci"][0],
              high=delta and delta["ci"][1]))
write("DEPTH",table)
table=[]
for label,v in data["mechanism"].items():
    if not isinstance(v,dict) or "served" not in v:
        continue
    arm,subset,slice_id=label.split("/")
    local=v["matched"]
    row=dict(arm=arm,subset=subset,slice=slice_id,n=v["n"],graphs=v["graphs"],
             gate_mean=v["g"]["mean"],p10=v["g"]["q"][0],p50=v["g"]["q"][1],p90=v["g"]["q"][2],
             within_sd=v["gstd"]["mean"],conditional_sd=v["conditional"]["mean"],
             spatial_sd=v["spatial"]["mean"],matched=local["n"],native=v["served"])
    if local["n"]:
        for name in ("g","amp","score","gap_shift"):
            m=local[name]
            for field in ("near","spare","less"):
                row[name+"_"+field]=m[field]
    for tag in ("mean","off"):
        alt=v[tag]
        row.update({tag+"_"+k:alt[k] for k in ("served","native_only","alt_only","both")})
        row[tag+"_tv"]=alt["tv"]["mean"]
        row[tag+"_native_vs_alt_power"]=alt["power"]["value"] if alt["power"] else None
    table.append(row)
write("GATES",table)
with (checked/"effects.csv").open(encoding="utf8") as f:
    effects=list(csv.DictReader(f))
rows=[]
groups={}
for arm in ("gated","damage_gated"):
    for seed in ("all","0","1"):
        a=[v for v in effects if v["arm"]==arm and (seed=="all" or v["seed"]==seed)
           and v["acute"]=="1" and v["g_diff"]]
        subset=[v for v in a if float(v["g_diff"])<0]
        groups[f"{arm}/{seed}"]=dict(joint=len(a),lower_gate=len(subset),
            lower_fragile_mass=sum(float(v["fragile_mass"])<0 for v in subset),
            lower_relative_score=sum(float(v["spatial_diff"])<0 for v in subset))
        if seed=="all":
            rows.extend(a)
write("ACUTE",rows)
audit.update(acute=groups,publish=sha(Path(__file__)))
shutil.copyfile(root/"results.json",dest/(prefix+".json"))
with (dest/(prefix+"_CHECK.json")).open("x",encoding="utf8") as f:
    json.dump(audit,f,allow_nan=False,indent=1)
print("SYNTHETIC RELEASE",len(rows),groups)

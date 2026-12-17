"""Validate the local external comparison without a GPU, SSH, extraction or model loading."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
TAR = ROOT / "archive/GENFP_EXTERNAL_COMPARISON_2026-12-14.tar.gz"
DIGEST = "9b0c2f92402de9978bf72a2a96ddf84fb25e9290297342f06c833d740607781c"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(key):
    return json.loads((RESULTS/key).read_bytes())


def table(key):
    with (RESULTS/key).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def archive():
    assert sha(TAR.read_bytes())==DIGEST
    with tarfile.open(TAR) as packed:
        manifest=json.loads(packed.extractfile("formal_files.json").read())
        seen=set()
        for f in packed:
            assert f.isfile() and not f.name.startswith("/") and ".." not in Path(f.name).parts
            if f.name=="formal_files.json":
                continue
            assert f.name not in seen and sha(packed.extractfile(f).read())==manifest[f.name]["sha256"],f.name
            seen.add(f.name)
        assert len(seen)==len(manifest)==1443
    files=list(Path(__file__).parent.glob("formal*.py"))
    for name in ("fsnet_linear.py","fsnet_water.py","pinet_projection.py"):
        files.append(Path(__file__).parent/name)
    for f in files:
        ast.parse(f.read_bytes(),filename=str(f))
        key=f.name if f.name.startswith("formal_") else f.relative_to(ROOT).as_posix()
        assert manifest[key]["sha256"]==sha(f.read_bytes()),key
    outputs=[f for f in RESULTS.glob("GENFP_FORMAL*_2026-12-14*") if f.suffix in (".json",".csv")]
    outputs.append(RESULTS/"GENFP_BASELINE_NATIVE_2026-12-14.json")
    for f in outputs:
        key=("wa/" if "FORMAL_WATER" in f.name else "")+f.name
        assert manifest[key]["sha256"]==sha(f.read_bytes()),key
    print("verified",len(seen),"archive members",len(files),"sources",len(outputs),"outputs")


def verify_linear():
    stem="GENFP_FORMAL_LINEAR_2026-12-14_"
    rows=table(stem+"ROWS.csv")
    assert len(rows)==7840 and len(table(stem+"MODELS.csv"))==80
    groups={}
    for r in rows:
        slot=groups.setdefault((r["task"],r["inputs"],r["seed"]),{})
        assert r["method"] not in slot
        slot[r["method"]]=r
    assert len(groups)==1960
    joint=0
    for method in ("pi","fsbox","fs"):
        valid=wins=0
        for slot in groups.values():
            a,b=slot["np"],slot[method]
            assert a["feasible"]==a["strict"]=="True" and a["ref"]==b["ref"]
            if b["feasible"]=="True":
                valid+=1
                wins+=float(a["J"])<float(b["J"])
        print(method,valid,wins)
        assert wins==valid=={"pi":1959,"fsbox":1918,"fs":1934}[method]
    joint=sum(g["pi"]["feasible"]==g["fsbox"]["feasible"]=="True" for g in groups.values())
    assert joint==1917
    print("three-way",joint)


def verify_water():
    stem="GENFP_FORMAL_WATER_2026-12-14_"
    rows=table(stem+"ROWS.csv")
    legacy=table(stem+"ORIGINAL.csv")
    assert len(rows)==1470 and len(legacy)==240
    expected={"nominal":(160,160,160),"tight":(152,140,160),"wide":(124,116,159),
              "city":(8,4,7),"original":(76,35,78)}
    for group,counts in expected.items():
        use=legacy if group=="original" else [r for r in rows if r["task"]==group]
        actual=tuple(sum(r["method"]==m and r["ok"]=="True" for r in use) for m in ("plain","pi","fs"))
        assert actual==counts and all(float(r["material"])<1e-10 and
            (float(r["gap"])<=1e-4)==(r["ok"]=="True") for r in use)
        print(group,actual)
    # Earlier fault-weighted runs are not a nominal comparison or an evaluation of Plain.
    old=read("GENFP_FSNET_WATER_COMPARISON_2026-12-11.json")
    previous=read("GENFP_TOP2_WATER_2026-12-13.json")
    assert old["service_tolerance_m"]==1e-4
    assert old["fsnet_runs"]["0"]["train_sha256"]!=previous["split_sha256"]["train"]
    assert old["fsnet_runs"]["0"]["selection_sha256"]!=previous["split_sha256"]["validation"]
    for key,c in old["cases"].items():
        if c["adapter"]["lambda_fail"]!=.5:
            continue
        a,b=([v for seed in c["rows"][m] for v in seed] for m in ("np","fsnet"))
        assert all(x["inputs_sha256"]==y["inputs_sha256"] for x,y in zip(a,b,strict=True))
        if key in ("id","ood42"):
            now=[r for r in legacy if r["method"]=="plain" and r["split"]==key]
            assert all(x["inputs_sha256"]==y["graph"] and c["graph_sha256"]==y["pool"]
                       for x,y in zip(a,now,strict=True))
        print("legacy .5",key,[sum(v["anchors"]["15"]["nom_max_deficit"]<=1e-4 for v in z) for z in (a,b)],len(a))


if __name__=="__main__":
    archive()
    verify_linear()
    verify_water()

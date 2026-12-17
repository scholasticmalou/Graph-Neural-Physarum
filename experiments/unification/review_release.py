"""Join the independent U13 replay with the original U11 chronological delivery ledger."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/"archive/genfp_release_20261216"
SOURCE = ROOT/"archive/genfp_budget_20261216/report/paths.csv.gz"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert __debug__
    ref = {}
    with gzip.open(SOURCE,"rt",encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            if row["arm"]=="shared" and row["t"] in ("1","15"):
                key = (row["packet"],row["block"],int(row["seed"]),int(row["slot"]),int(row["t"]))
                assert key not in ref
                ref[key]=row
    assert len(ref)==6684
    models = BASE/"models/manifest.json"
    for name, v in json.loads(models.read_bytes())["models"].items():
        assert digest(models.parent/name)==v["sha256"]
    idx = BASE/"inputs/index.json"
    assert digest(Path(__file__).with_name("prepare_release_replay.py"))==json.loads(idx.read_bytes())["source"]
    stats,table = {},[]
    for stage in ("cpu","cuda","full"):
        folder=BASE/"replay"/stage
        meta=json.loads((folder/"complete.json").read_bytes())
        assert meta["pin"]["models"]==digest(models) and meta["pin"]["inputs"]==digest(idx)
        for file,h in meta["pin"]["scripts"].items():
            assert digest(ROOT/file)==h, file
        t = 1 if stage=="cuda" else 15
        by_family = defaultdict(Counter)
        seen = set()
        costs = Counter()
        xmax=jmax=0.
        for name,h in meta["files"].items():
            p = folder/(name+".json")
            assert digest(p)==h
            data = json.loads(p.read_bytes())
            assert data["pin"]==meta["pin"]
            for block,metrics in data["blocks"].items():
                costs.update(metrics["calls"])
                xmax=max(xmax,metrics["x_max"])
                jmax=max(jmax,metrics["cost_max"])
                for i,best_at in enumerate(metrics["best_at"]):
                    key=(data["name"],block,data["seed"],i,t)
                    assert key not in seen
                    seen.add(key)
                    old=ref[key]
                    assert int(old["best_at"])==best_at, key
                    result={}
                    for src,dst in (("best","best_win"),("last","last_win"),("held","held"),("last_ok","last_ok")):
                        if old["family"]=="event" and src in ("best","last"):
                            dst=src+"_ok"
                        value=metrics[src][i]
                        assert str(value)==old[dst], (key,src,value,old[dst])
                        result[src]=int(value)
                    result["n"]=1
                    by_family[old["family"]].update(result)
        if stage=="full":
            assert seen=={k for k in ref if k[-1]==15}
            assert costs==dict(loaded=53472,forward=200520,transpose=100260,reference_solves=6720,reference_columns=29040)
            assert xmax==jmax==0.
        for family,count in sorted(by_family.items()):
            table.append(dict(stage=stage,family=family,**count))
        stats[stage]=dict(complete=digest(folder/"complete.json"),seconds=meta["seconds"],trajectories=len(seen),
                          states=(t+1)*len(seen),x_max=xmax,j_max=jmax,calls=dict(costs))
        print(stage,stats[stage])
    with (BASE/"delivery.csv").open("w",encoding="utf8",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=table[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    (BASE/"verified.json").write_text(json.dumps(dict(ledger=digest(SOURCE),replays=stats,
                delivery=digest(BASE/"delivery.csv")),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()

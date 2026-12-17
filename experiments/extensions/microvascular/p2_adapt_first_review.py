"""Post hoc T0 geometry checks only; the locked X25 closed-loop gates remain unchanged."""
from pathlib import Path
import csv
import hashlib
import json
import statistics

ROOT=Path(__file__).resolve().parents[3]
HOME=ROOT/"archive/micro_feedback_adapt_20261216"
STEM="GENFP_MICRO_FEEDBACK_ADAPT_2026-12-16"
OUT=HOME/"report"


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def load(folder,source,file,entry="csv"):
    part=HOME/folder
    doc=json.loads((part/"complete.json").read_bytes())
    assert doc["parent"]==sha(HOME/"release/complete.json")
    assert doc.get("source",doc.get("code"))==sha(Path(__file__).with_name("p2_adapt_"+source+".py"))
    assert doc[entry]==sha(part/file)
    with (part/file).open(encoding="utf8") as fp:
        return list(csv.DictReader(fp))


def summary():
    geometry=load("geometry","geometry","directions.csv","directions")
    reports=load("geometry","geometry","regions.csv","regions")
    steps=load("first_check","first_check","steps.csv")
    match=load("matched","matched","volume.csv")
    assert len(steps)==1792 and len(match)==len(geometry)==896
    assert max(abs(float(r["tv"])-float(r["goal"])) for r in match)<2e-12
    key=lambda r:(r["graph"],r["seed"])
    supply={(key(r),r["case"]):r for r in geometry}
    assert len(supply)==896
    observed={key(r):float(r["gain"]) for r in steps if r["case"]=="current" and r["side"]=="D"}
    assert len(observed)==224
    bad={k for k,v in observed.items() if v<=1.e-8}
    assert len(bad)==67
    rows=[]
    for rule,scope in [("fixed_alpha",steps),("equal_tv",match)]:
        for group in ("all","first_D_loss"):
            for arm in ("current","u","c","flat"):
                include=[r for r in scope if r["case"]==arm and (group=="all" or key(r) in bad)]
                entry=dict(rule=rule,group=group,case=arm)
                wins={}
                for side in ("D","N") if rule=="fixed_alpha" else ("D",):
                    cases=[r for r in include if r.get("side","D")==side]
                    assert len(cases)==(224 if group=="all" else 67)
                    works=lambda r:float(r["margin"])>=0 and float(r["gain"])>1e-8
                    wins[side]={key(r) for r in cases if works(r)}
                    entry[side+"_ok"]=sum(float(r["margin"])>=0 for r in cases)
                    entry[side+"_win"]=len(wins[side])
                    entry[side+"_gain_pct"]=100*statistics.mean(float(r["gain"]) for r in cases)
                    entry[side+"_min_margin"]=min(float(r["margin"]) for r in cases)
                    if side=="D":
                        bot=top=0
                        for r in cases:
                            d=supply[key(r),arm]
                            assert abs(observed[key(r)]-float(d["realized"]))<1.e-9
                            low,high=(float(d["lower"]),float(d["upper"])) if rule=="fixed_alpha" else (float(r["lo"]),float(r["hi"]))
                            assert low-1.e-9<=1-float(r["gain"])<=high+1.e-9
                            top+=int(high<1-1.e-8)
                            bot+=int(low>1.)
                        entry.update(cert_down=top,cert_up=bot,ambiguous=len(cases)-top-bot)
                entry["joint"]=len(wins["D"]&wins["N"]) if len(wins)==2 else None
                rows.append(entry)
    regions=[]
    for side in ("D","N","event"):
        for stage in ("T1","T2-15"):
            part=[r for r in reports if r["side"]==side and r["stage"]==stage]
            regions.append(dict(side=side,phase=stage,**{k:sum(int(r[k]) for r in part)
                           for k in ("n","loose","out","loose_out","losses","loose_loss")}))
    for label,table in [("FIRST",rows),("REGIONS",regions)]:
        with (OUT/f"{STEM}_{label}.csv").open("w",newline="") as fp:
            writer=csv.DictWriter(fp,fieldnames=list(table[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    print("PASS",len(steps),len(match),len(bad))


if __name__=="__main__":
    summary()

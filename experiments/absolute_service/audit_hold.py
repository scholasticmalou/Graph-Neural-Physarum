"""P1a: verify hold outcomes and read already-logged training gradients, no model execution."""
from collections import Counter
import json
import math
from pathlib import Path
from statistics import fmean, median
import sys

from check_queries import ARCHIVE as P0, INDEX_SHA
from hold import OLD, OLD_SHA
from verify import NAME, sha, read, read_csv

CLIP = 1.0  # a.GRAD_CLIP from the sealed O training stack


def summarize_log(records):
    losses = [r["loss"] for r in records]
    gradient = [r["norm"] for r in records]
    return dict(n=len(records), losses=list(map(fmean,zip(*losses))),
                pressure_active=sum(v[0]>0 for v in losses),
                preclip_mean=fmean(gradient), preclip_median=median(gradient),
                clipped=sum(v>CLIP for v in gradient))


def ledger():
    pooled, divergence = {"rel":[], "abs":[]}, {}
    for seed in (0,1):
        label = f"sec{seed}"
        logs = []
        starts = []
        for tag,root in (("rel",OLD), ("abs",P0)):
            record = read(root/"sealed.json")["runs"][label]
            f = root/label/"history.json"
            assert sha(f)==record["history"]
            starts.append(record["initial"])
            history = read(f)
            assert len(history)==192
            logs.append(history)
            pooled[tag].extend(history)
        assert starts[0]==starts[1]
        for a,b in zip(*logs,strict=True):
            assert all(a[k]==b[k] for k in ("step","ids","nom","head","task","rate"))
        a,b = next((x,y) for x,y in zip(*logs,strict=True) if x["loss"]!=y["loss"])
        for x,y in list(zip(*logs))[:a["step"]-1]:
            assert x["loss"]==y["loss"] and x["loss"][0]==0 and x["norm"]==y["norm"]
        assert a["loss"][1:]==b["loss"][1:]
        event = dict(step=a["step"],task=a["task"],head=a["head"],
                     old=a["loss"],new=b["loss"],preclip=[a["norm"],b["norm"]])
        # At initialization only the final weight of the residual head can have
        # nonzero gradient. Old pressure is zero, isolating the efficiency sum.
        if a["step"]==1 and a["loss"][0]==0:
            e,t = [math.sqrt(z["norm"]**2-z["grad"]**2) for z in (a,b)]
            event.update(initial_body=[e,t],pressure_to_joint_efficiency_bounds=[abs(t-e)/e,(t+e)/e])
        divergence[label] = event
    output = {}
    for name,items in (("pool",pooled),("seed0",{k:v[:192] for k,v in pooled.items()}),
                       ("seed1",{k:v[192:] for k,v in pooled.items()})):
        output[name] = {}
        for group in ("all","tight","wide","head0","head1"):
            def subset(r):
                return group in ("all",r["task"],"head"+str(r["head"]))
            a,b = (summarize_log([r for r in records if subset(r)]) for records in items.values())
            output[name][group] = dict(rel=a,abs=b,pressure_ratio=b["losses"][0]/a["losses"][0])
    return dict(history=output,first_difference=divergence)


def fixed_states():
    out = {}
    for prefix in ("relative","absolute"):
        index = P0/(prefix+"_audit.json")
        assert sha(index)==read(P0/(NAME+".json"))["audits"][prefix]
        losses = []
        for filename,d in read(index)["files"].items():
            if "_sec" not in filename or not filename.endswith("_wide.json"):
                continue
            src = P0/"training_audit"/filename
            assert sha(src)==d
            for r in read(src)["rows"]:
                losses.extend(zip(r["old_loss"],r["abs_loss"],strict=True))
        assert len(losses)==256*15
        x,y = zip(*losses)
        assert all(a<=b+1.e-12 for a,b in losses)
        out[prefix] = dict(n=len(x),means=[fmean(x),fmean(y)],ratio=fmean(y)/fmean(x),
                           active=[sum(v>0 for v in col) for col in (x,y)],
                           newly_active=sum(a==0 and b>0 for a,b in losses))
    return out


def verify_rows(dest,summary):
    # Independently rebuild T0-T15 transitions using the validated binary histories.
    def key(r):
        return (r["task"],r["seed"],r["head"],r["key"],r["arm"])
    path = P0/(NAME+"_PATHS.csv")
    assert sha(path)==read(P0/(NAME+".json"))["tables"][path.name]
    states = {key(r):r["states"] for r in read_csv(path) if r["regime"]=="abs"}
    assert len(states)==4800
    rows = read_csv(dest/"cuts.csv")
    assert len({(key(r),r["cut"]) for r in rows})==len(rows)==14400
    buckets = {}
    for r in rows:
        s = states[key(r)]
        j = s.find("1") if r["cut"]=="first" else int(r["cut"])
        assert j==int(r["j"])
        if j<0 or j>=15 or s[j]=="0":
            expected = "ineligible"
        else:
            assert float(r["net"])<=float(r["move"])+1.e-12
            if "0" in s[j:]:
                assert int(r["first_exit"])==s.index("0",j)
                expected = "returned" if s[-1]=="1" else "lost"
            else:
                expected = "saved" if float(r["start_kw"])>math.exp(1.e-8)*float(r["end_kw"]) else "flat_or_worse"
        assert expected==r["outcome"]
        if r["cut"]=="3" and r["task"]=="wide":
            buckets.setdefault(key(r)[:-1],{})[r["arm"]]=expected
    shared = [v for v in buckets.values() if "ineligible" not in v.values()]
    entry = summary["hold"]["wide/T3/all"]
    assert len(shared)==entry["paired"]["common"]
    paired = {k:Counter(v[k] for v in shared) for k in ("plain","sec")}
    sec = entry["sec"]
    assert paired["sec"]["saved"]-paired["plain"]["saved"]==round(
        len(shared)*entry["paired"]["coverage_diff_pp"]["value"]/100)
    admit = []
    for seed in (0,1):
        v = summary["hold"][f"wide/T3/seed{seed}"]["sec"]
        admit.append(v["saved"]>0 and v["power_pct"]<0 and v["lost"]+v["returned"]>0)
    assert sec["saved"]+sec["flat_or_worse"]+sec["lost"]+sec["returned"]==sec["eligible"]
    return dict(paired_T3=paired, P1b_eligible_by_seed=admit, P1b_eligible=all(admit))

def normal(dest):
    rows = read_csv(dest/"nominal.csv")
    assert len({(r["key"],r["seed"],r["head"]) for r in rows})==len(rows)==800
    for r in rows:
        assert abs(sum(float(r[k]) for k in ("early","middle","late"))-float(r["total"]))<1.e-12
    table = {}
    for size in ("all","id","ood"):
        for seed in ("all","0","1"):
            same = [r for r in rows if r["head"]=="1" and size in ("all",r["size"])
                    and seed in ("all",r["seed"])]
            for part in ("all","tail","rest"):
                group = [r for r in same if part=="all" or (part=="tail")==bool(int(r["tail"]))]
                if not group:
                    continue
                entry = dict(n=len(group),early_worse=sum(float(r["early"])>0 for r in group))
                for k in ("early","middle","late","total","w1_log"):
                    entry[k] = 100*math.expm1(fmean(float(r[k]) for r in group))
                table[f"{size}/{seed}/{part}"] = entry
    return table


if __name__=="__main__":
    dest = Path(sys.argv[1])
    summary = read(dest/"summary.json")
    assert summary["source"]==sha(Path(__file__).with_name("hold.py"))
    assert summary["evaluated"]==INDEX_SHA and summary["previous"]==OLD_SHA
    for f,d in summary["files"].items():
        assert sha(dest/f)==d
    audit = dict(script=sha(Path(__file__)),summary=sha(dest/"summary.json"),
                 **verify_rows(dest,summary),normal_diff_head=normal(dest),
                 **ledger(),fixed_E12_wide=fixed_states())
    with (dest/"audit.json").open("x",encoding="utf-8") as fp:
        json.dump(audit,fp,indent=2,allow_nan=False)
    print("P1a verified",audit["paired_T3"],audit["P1b_eligible_by_seed"])

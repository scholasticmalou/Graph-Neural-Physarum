"""Check the acceleration gate against source hashes and time only complete CDU cycles."""
import json
from datetime import datetime
from pathlib import Path
from statistics import mean

from experiments.coordination.wireless_external import sha

OUT=Path(__file__).resolve().parents[2]/"archive/genfp_cdu_full_20261217"
SPEED=OUT/"speed"


def read(path):
    return json.loads(path.read_bytes())


def check(report):
    assert report["stamp"]==read(OUT/"gate.json")["stamp"]
    for f,digest in report["files"].items():
        assert sha(Path(__file__).with_name(f+".py"))==digest,f
    assert [r["width"] for r in report["kernel"]]==[2,3,256]
    assert all(r["forward"]==r["backward"]==0 for r in report["kernel"])
    for m,n in (("primal",3),("dual",2)):
        v=report[m]
        assert v["passed"] and len(v["seconds"])==len(v["baseline"])==n
        assert set(v["errors"])=={"params","grads","cpu_rng","cuda_rng","loss","adam","multiplier"}|(
            {"da"} if m=="primal" else set())
        assert all(x["absolute"]==0 and x["relative"]==0 for x in v["errors"].values())


def timing(history,switched,io_switch=None):
    samples={"before":[[],[]],"after":[[],[]]}
    if io_switch is not None:
        assert switched<io_switch<history[-1]["completed"]
        samples["pipelined"]=[[],[]]
    for prev,cur in zip(history,history[1:]):
        i=cur["cycle"]
        assert i==prev["cycle"]+1 and cur["completed"]==i+1
        assert cur["dual_updates"]==8*(i+1) and cur["primal_updates"]==256*(i//25)
        if i in (switched,io_switch):
            continue  # exclude handoff, import, compilation, and warmup
        elapsed=(datetime.fromisoformat(cur["utc"])-datetime.fromisoformat(prev["utc"])).total_seconds()
        assert elapsed>0
        group="before" if i<switched else "after"
        if io_switch is not None and i>io_switch:
            group="pipelined"
        samples[group][int(i%25==0)].append(elapsed)
    n=history[-1]["completed"]
    nheavy=79-(n-1)//25
    result=dict(complete=n,remaining_heavy=nheavy,remaining_normal=2000-n-nheavy)
    for group,(light,heavy) in samples.items():
        result[group]=dict(light_n=len(light),heavy_n=len(heavy),light_s=mean(light) if light else None,
                           heavy_s=mean(heavy) if heavy else None)
        if light and heavy:
            result[group]["remaining_hours"]=(mean(light)*(2000-n-nheavy)+mean(heavy)*nheavy)/3600
    return result


def audit():
    verify=read(SPEED/"fused.json")
    check(verify)
    original=read(SPEED/"handoff.json")
    active=read(SPEED/"active.json")
    assert original["gate"]==active["gate"]==sha(SPEED/"fused.json")
    assert original["new_driver"]==active["driver"]==sha(Path(__file__).with_name("cdu_accel_run.py"))
    current=read(OUT/"status.json")
    switch=original["old"]["completed"]
    assert current["stage"] in ("training","trained") and current["completed"]>switch
    history=[read(OUT/"history"/f"{i:04d}.json") for i in range(current["completed"])]
    # The driver writes history, then checkpoint, then a separately timestamped status.
    old=original["old"]
    assert all(old[k]==v for k,v in history[switch-1].items() if k!="utc")
    assert history[switch-1]["utc"]<=old["utc"]<=original["utc"]<=active["utc"]<=history[switch]["utc"]
    io_switch=None
    if (SPEED/"io_active.json").exists():
        handoff=read(SPEED/"io_handoff.json")
        resumed=read(SPEED/"io_active.json")
        for key,filename in (("driver","cdu_checkpoint_run.py"),("writer","cdu_checkpoint.py")):
            assert handoff[key]==resumed[key]==sha(Path(__file__).with_name(filename))
        assert handoff["roundtrip"] and resumed["roundtrip"]
        assert handoff["source"]==resumed["source"]==original["checkpoint"]
        assert handoff["gate"]==resumed["gate"]==active["gate"]
        boundary=handoff["old"]
        io_switch=boundary["completed"]
        assert boundary["pid"]==active["pid"] and current["pid"]==resumed["pid"]
        assert all(boundary[k]==v for k,v in history[io_switch-1].items() if k!="utc")
        assert history[io_switch-1]["utc"]<=boundary["utc"]<=handoff["utc"]<=resumed["utc"]<=history[io_switch]["utc"]
    return dict(utc=history[-1]["utc"],switched=switch,io_switch=io_switch,
                **timing(history,switch,io_switch))


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))

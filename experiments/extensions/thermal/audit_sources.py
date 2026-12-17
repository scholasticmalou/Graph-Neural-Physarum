"""Check externally hosted inputs without republishing their underlying datasets."""
import csv
import hashlib
import io
import json
import subprocess
from pathlib import Path

import numpy as np

LAB = "https://apmonitor.com/do/uploads/Main/tclab_dyn_data2.txt"
SAT = ("https://raw.githubusercontent.com/AcubeSAT/esatan-models/"
       "18ace5b528854783dd4aba8301add7134c78bf9e/cubesat/v2/model/")


def fetch(url):
    raw = subprocess.check_output(["curl","--fail","--silent","--show-error","--location",
                                   "--max-time","35","--max-filesize","1048576",url])
    return raw.decode("utf-8-sig"), dict(url=url,sha256=hashlib.sha256(raw).hexdigest(),size=len(raw))


def measured():
    text, source = fetch(LAB)
    rows = list(csv.reader(io.StringIO(text)))
    assert rows[0] == ["Time","H1","H2","T1","T2"]
    arr = np.asarray(rows[1:],dtype=float)
    time = arr[:,0]
    assert np.isfinite(arr).all() and (np.diff(time)==1).all()
    assert (arr[:,1:3]>=0).all() and (arr[:,1:3]<=100).all()
    changes = np.flatnonzero(np.any(np.diff(arr[:,1:3],axis=0)!=0,axis=1))+1
    segments = []
    for ix in np.split(np.arange(len(arr)),changes):
        a, b = time[ix[0]], time[ix[-1]]
        # Hold until the next command, not beyond the last measurement.
        duration = min(b+1,time[-1])-a
        part = dict(start=a,last_sample=b,duration_s=duration,passed=False)
        if duration >= 180:
            end = a+duration
            windows = []
            for left in [end-120,end-60]:
                mask = (time>=left)&(time<left+60)
                assert mask.sum()==60
                t = time[mask]
                temp = arr[mask,3:]+273.15
                slope = np.polyfit(t-t.mean(),temp,1)[0]
                windows.append((slope,temp.mean(axis=0)))
            part.update(slope_max=float(np.max(np.abs([w[0] for w in windows]))),
                        shift_max=float(np.abs(windows[0][1]-windows[1][1]).max()))
            part["passed"] = part["slope_max"]<=.002 and part["shift_max"]<=.2
        segments.append(part)
    return dict(source=source, samples=len(arr), fields=rows[0],
                ranges_original=np.stack((arr.min(0),arr.max(0))).T.tolist(),
                segments=segments,eligible=sum(p["passed"] for p in segments))


def engineering():
    template, source = fetch(SAT+"cases/summer-2022_Hot_6LTAN_Nominal_Nadir_600.tpl")
    blocks = {}
    for key in ["NODES","CONDUCTORS"]:
        body = template.split("$"+key,1)[1].split("$",1)[0]
        assert f"GENCODE {key}" in body
        blocks[key] = sum(bool(s.strip()) and not s.strip().startswith("#") for s in body.splitlines())
    ptr, file = fetch(SAT+"summer-2022.xml")
    version, oid, length = ptr.strip().splitlines()
    assert version == "version https://git-lfs.github.com/spec/v1" and oid.startswith("oid sha256:")
    return dict(template=source, explicit_rows=blocks, model_pointer=file,
                expected_sha256=oid.split(":")[1], expected_size=int(length.split()[1]))


if __name__ == "__main__":
    evidence = dict(lab=measured(),satellite=engineering())
    path = Path(__file__).resolve().parents[3]/"results/GENFP_THERMAL_DATA_2026-12-16_SOURCES.json"
    print(json.dumps(evidence,indent=2))
    with path.open("x",encoding="utf8") as out:
        json.dump(evidence,out,indent=2,allow_nan=False)

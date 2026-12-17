"""HERMES demonstrator: convert published measured steady temperatures to SI, no fitting."""
import csv
import hashlib
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

URL = ("https://mdpi-res.com/d_attachment/applsci/applsci-13-05452/"
       "article_deploy/applsci-13-05452.xml")
DOI = "10.3390/app13095452"
OUT = Path(__file__).resolve().parents[3]/"results"
STEM = "GENFP_THERMAL_DATA_2026-12-16_HERMES"


def clean(node):
    return " ".join("".join(node.itertext()).split()).replace("\u2212", "-")


def convert(payload):
    root = ET.fromstring(payload)
    assert DOI in [clean(d) for d in root.findall(".//article-id")]
    assert "creativecommons.org/licenses/by/4.0" in clean(root.find(".//license"))

    def table(i):
        block = root.find(f".//table-wrap[@id='applsci-13-05452-t{i:03d}']")
        return [[clean(z) for z in row] for row in block.findall(".//tr")]

    heaters = table(1)
    assert heaters[0][-1]=="Power [W]"
    power = {z[0]:float(z[-1]) for z in heaters[1:]}
    assert list(power)==["pch1","pch2","pch3"] and abs(sum(power.values())-3.48)<1e-10
    labels, states, *temps = table(5)
    assert labels[2:]==["0 \u00b0C","-25 \u00b0C","30 \u00b0C"]
    assert states[:2]==["Off","On"] and states==states[:3]*3
    assert len(temps)==len({row[1] for row in temps})==18
    result, deltas, errors = [],{},[]
    for k,setpoint in enumerate([0,-25,30]):
        for row in temps:
            sensor = row[1]
            off,on,printed = map(float,row[2+3*k:5+3*k])
            errors.append(abs(on-off-printed))
            deltas.setdefault(sensor,[]).append(round(on-off,2))
            role = ("interface" if sensor=="tc5" else "base" if sensor in ("tc16","tc18")
                    else "shield" if sensor in ("tc12","tc17","tc19","tc20") else "payload")
            for active,deg in enumerate([off,on]):
                result.append(dict(asset_id="HERMES_DM",condition_id=f"SP{k+1}_{active}",
                                   setpoint_K=round(setpoint+273.15,2),heaters_on=active,
                                   **{f"{n}_W":v*active for n,v in power.items()},
                                   sensor=sensor,role=role,T_K=round(deg+273.15,2)))
    assert max(errors)<=.010001 and np.isfinite([r["T_K"] for r in result]).all()
    assert len(set((r["condition_id"],r["sensor"]) for r in result))==108
    info = dict(source=URL,doi=DOI,license="CC BY 4.0 https://creativecommons.org/licenses/by/4.0/",
                attribution="Matteo Quirino et al., Applied Sciences 13 (2023), 5452, Tables 1 and 5",
                changes="Kelvin conversion, source channel grouping and measured on-minus-off differences",
                input_sha256=hashlib.sha256(payload).hexdigest(),asset_count=1,condition_count=6,
                rows=len(result),error_from_rounding_K=round(max(errors),5),delta_K=deltas,
                status="reported steady-state checkpoints only; no inference of topology or conductance")
    return result,info


if __name__=="__main__":
    payload = subprocess.check_output(["curl","-fsSL","--max-time","40","--max-filesize","5000000",URL])
    data,meta = convert(payload)
    path = OUT/(STEM+".csv")
    with path.open("x",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=data[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    meta["output_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.with_suffix(".json").open("x",encoding="utf8") as f:
        json.dump(meta,f,indent=2,allow_nan=False)
    print(meta)

"""Original project single-source ID/OOD42 inputs, scored with the common nominal task."""
import json
from pathlib import Path
import sys
import torch
from run_genfp import _split_specs, generate_synthetic_water_dataset
from run_genfp_water_w1_independent import topology_keys
from formal_water_score import one,lock,metric,t,batch_fingerprint,uniform_native_shares,sha256_file
from formal_summary import save
from formal_water_raw import raw

NAME="GENFP_FORMAL_WATER_2026-12-14"
METHODS=("plain","fs","pi")


def seen():
    refs=set()
    for pack in (t.verify_panels(Path("panels.pt"),"cpu")[0]["train"],):
        refs.update(topology_keys(pack[0]))
    refs.update(t.read("frozen.json")['train']['keys'])
    for v in t.read("test/seal.json").values():
        refs.update(v["keys"])
    return refs


def run(method,s):
    m,w=lock(method,s)
    used=seen()
    rows=[]
    saved=[]
    for name in ("id","ood42"):
        spec=_split_specs("water",False)[name]
        pool=generate_synthetic_water_dataset(**spec,dtype=torch.float64)
        keys=list(topology_keys(pool))
        assert not used.intersection(keys) and len(set(keys))==len(keys)
        used.update(keys)
        assert torch.all(pool.effective_res_mask().sum(1)==1)
        for i,key in enumerate(keys):
            g=pool.slice(slice(i,i+1))
            c=t.ADAPTER.coordinates(g)
            x=uniform_native_shares(c)
            r,y=one(m,method,g,x,None,x,t.ADAPTER)
            if method=="fs":
                pre=metric(g,t.ADAPTER,raw(m,g,x,t.ADAPTER))
                r.update(raw_ok=pre["ok"],raw_J=pre["J"],raw_gap=pre["gap"])
            rows.append(r|dict(seed=s,method=method,split=name,idx=i,key=key,graph=batch_fingerprint(g),
                               weights=w,pool=batch_fingerprint(pool)))
            saved.append(y)
    root=Path("eval")/f"{method}{s}_legacy"
    assert len(rows)==40
    torch.save(saved,root.with_suffix(".pt"))
    t._write_json(root.with_suffix(".json"),dict(rows=rows,sha256=sha256_file(root.with_suffix(".pt"))))
    print(method,s,len(rows),sum(r["ok"] for r in rows))


def verify():
    rows=[]
    for m in METHODS:
        for s in (0,1):
            stem=Path("eval")/f"{m}{s}_legacy"
            d=t.read(stem.with_suffix(".json"))
            assert d["sha256"]==sha256_file(stem.with_suffix(".pt"))
            designs=torch.load(stem.with_suffix(".pt"),weights_only=True)
            data={name:generate_synthetic_water_dataset(**_split_specs("water",False)[name],dtype=torch.float64)
                  for name in ("id","ood42")}
            for r,y in zip(d['rows'],designs,strict=True):
                i=r["idx"]
                g=data[r["split"]].slice(slice(i,i+1))
                assert batch_fingerprint(g)==r['graph']
                if not r['failure']:
                    z=metric(g,t.ADAPTER,y)
                    assert z["ok"]==r["ok"] and z["J"]==r["J"]
                rows.append(r)
    assert len(rows)==240 and len({r["graph"] for r in rows})==40
    save(NAME,"ORIGINAL",rows)
    print("verified",len(rows))


if __name__=="__main__":
    torch.set_num_threads(1)
    t.enable_strict_determinism(0)
    if sys.argv[1]=="verify":
        verify()
    else:
        run(sys.argv[1],int(sys.argv[2]))

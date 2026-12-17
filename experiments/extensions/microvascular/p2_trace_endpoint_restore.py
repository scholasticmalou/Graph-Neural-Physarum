"""Recover only missing X7 archive bytes, never modify X7 or the sealed X8 choices."""
from pathlib import Path
import os
import sys
import shutil
from time import perf_counter
import torch

sys.path.append(str(Path(os.environ["GENFP_X7"])/"experiments/extensions/microvascular"))
from p2_trace_endpoint import compare, OUT, JOBS, SPLITS, sha, read, panels, save


def recover(parent):
    target=parent/"endpoint_x7"
    target.mkdir(exist_ok=True)
    manifest=target/"manifest.json"
    assert not manifest.exists()
    ep=OUT/"extract/endpoint.json"
    assert sha(ep)=="f5dbc0f5efce14583affc81807d3c9db471a8844abc067f5834610e8312a099a"
    old=read(ep)
    assert sha(OUT/"extract/verified.json")==old["source"]
    source=read(OUT/"extract/verified.json")
    sealed=sha(parent/"choices.json")
    assert sealed=="42a74e42867ce752f7381d95517ac8441a8c163930281ba86af2346a0c97cfaa"
    jobs=[(j,k,p) for j in JOBS for k in SPLITS for p in ("z","p")]
    stats=[]
    groups=panels()
    start=perf_counter()
    for (label,part,pol),r in zip(jobs,old["ledger"],strict=True):
        assert r["file"]==f"{part}_{pol}.npz"
        origin=OUT/"endpoint"/r["file"]
        path=target/(label+"_"+r["file"])
        earlier=read(OUT/"extract"/(label+".json"))["pack"]["details"][part]
        assert sha(OUT/"extract"/(label+".json"))==source["entries"][label]
        units=0
        compare_args=(label,part,pol,groups[part][0]["D"],groups[part][1],earlier)
        verified=False
        if sha(origin)==r["digest"]:
            how="original"
            if not path.exists():
                shutil.copyfile(origin,path)
        else:
            how="replay"
            receipt=path.with_suffix(".json")
            if not path.exists():
                rows,meta=compare(*compare_args,destination=target)
                expected=[v for v in old["records"] if (v["label"],v["split"],v["policy"])==(label,part,pol)]
                assert rows==expected and meta["digest"]==r["digest"]
                assert meta["cost"]==r["cost"] and meta["file"]==path.name
                save(receipt,dict(identical=True,rows=len(rows),original=sha(ep),**meta))
            receipt=read(receipt)
            assert receipt["digest"]==r["digest"] and receipt["identical"]
            verified=True
            units=receipt["cost"]["equilibria"]
        assert sha(path)==r["digest"]
        try:
            compare(*compare_args,destination=target)
        except FileExistsError:
            pass
        else:
            raise AssertionError("repeated name accepted")
        stats.append(dict(file=path.name,how=how,sha256=sha(path),ledger_check=verified,restored_solves=units))
        print(path.name,how,units,flush=True)
    assert len({v["file"] for v in stats})==len(jobs)
    assert sum(k["restored_solves"] for k in stats)==9348
    assert sha(parent/"choices.json")==sealed
    save(manifest,dict(source=sha(ep),choice=sealed,endpoint=sha(Path(__file__).with_name("p2_trace_endpoint.py")),
                       code=sha(Path(__file__)),seconds=perf_counter()-start,items=stats))
    print("RESTORED",sha(manifest),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    recover(Path(os.environ["GENFP_X8"]))

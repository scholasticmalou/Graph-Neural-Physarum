"""Collect our run ledger, designs and checkpoints; no third-party source trees or dependency wheels."""
import hashlib
import json
from pathlib import Path
import tarfile

ROOT=Path.cwd()
OUT=ROOT.parent/(ROOT.name+"_evidence.tar.gz")
LEDGER="formal_files.json"


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def add_file(mapping,file,alias=None):
    assert file.is_file() and not file.is_symlink()
    k=alias or file.relative_to(ROOT).as_posix()
    if k in mapping:
        assert mapping[k]==file
    mapping[k]=file


def main():
    assert Path("audit_suite_gamma1_5.json").is_file()
    for name in ("suite_evaluator","box_evaluator"):
        assert "frozen runs" in Path(name+".log").read_text()
    mapping={}
    for mask in ("formal*.py","*.log","GENFP*.csv","GENFP*.json","audit_suite*.json","parity.json",
                 "pi_native.xml","gwtf.json","fs_native.json","phase2_3_unified_results.json","free_version.py",
                 "src/*.py","experiments/*.py","experiments/baselines/*.py","capped/**/*.py","unbounded/**/*.py",
                 "native/*/config.json","native/*/done.json","native/*/audit*.npz",
                 "pinet/src/benchmarks/QP/results/**/*.npz","pi_run_?/src/benchmarks/QP/results/**/*.npz"):
        for f in ROOT.glob(mask):
            add_file(mapping,f)
    for folder in ("linear","linear_free","suite_b_fullcover","suite_gamma1_5","suite_h1","wa"):
        for f in (ROOT/folder).rglob("*"):
            if f.is_file() and not f.is_symlink() and f.suffix in (".pt",".json",".log",".csv") and f.name!="progress.pt":
                add_file(mapping,f)
    for seed in (0,1,2,3,4):
        hist=ROOT/"np"/("accelerated" if seed>=2 else "")/"sparse"/f"seed{seed}"
        for path in ("rung3/best.pt","protocol.json","formal.json"):
            add_file(mapping,hist/path)
    add_file(mapping,ROOT/"np/sparse_refs.json")
    for name in ("panels.pt","frozen.json","train.pt"):
        add_file(mapping,(ROOT/"wa"/name).resolve(),"wa/"+name)
    prior=Path("/mnt/data01/Zhangxuheng/bioai_single_o_20261214_lPCuBe")
    add_file(mapping,prior/"sealed.json","prior_plain/sealed.json")
    for seed in (0,1):
        for name in (f"archived_w1/probe{seed}/run.json", f"prior/out/margin{seed}/manifest.json",
                     f"prev/out/both{seed}/history.json"):
            add_file(mapping,(ROOT/"wa"/name).resolve(),"wa/"+name)
        for name in ("e12.pt","done.json","history.json"):
            k=f"plain{seed}/"+name
            add_file(mapping,prior/k,"prior_plain/"+k)
    manifest={k:dict(bytes=f.stat().st_size,sha256=digest(f)) for k,f in sorted(mapping.items())}
    Path(LEDGER).write_text(json.dumps(manifest,indent=2))
    with tarfile.open(OUT,"x:gz",compresslevel=5) as tar:
        tar.add(LEDGER)
        for k,f in mapping.items():
            tar.add(f,arcname=k,recursive=False)
    print(OUT.name,len(mapping),OUT.stat().st_size,digest(OUT))


if __name__=="__main__":
    main()

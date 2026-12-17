"""Package only the checked runtime dependencies, both checkpoints, and a tested example."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/"archive/genfp_release_20261216"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    full = BASE/"replay/full/complete.json"
    verified = json.loads((BASE/"verified.json").read_bytes())
    assert __debug__ and digest(full)==verified["replays"]["full"]["complete"]
    pin = json.loads(full.read_bytes())["pin"]
    files = {k:ROOT/k for k in pin["scripts"] if not k.startswith("experiments/unification/")}
    for k,p in files.items():
        assert digest(p)==pin["scripts"][k], k
    manifest = BASE/"models/manifest.json"
    assert digest(manifest)==pin["models"]
    files["models/manifest.json"]=manifest
    for key,model in json.loads(manifest.read_bytes())["models"].items():
        path=manifest.parent/key
        assert digest(path)==model["sha256"]
        files["models/"+key]=path
    files["README.md"]=ROOT/"src/genfp/README.md"
    target=BASE/"GenFP-shared-v1.zip"
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d)
        sample=files["README.md"].read_text(encoding="utf8")
        example=sample.split("```python")[1].split("```")[0]
        for file,p in sorted(files.items()):
            out=folder/file
            out.parent.mkdir(exist_ok=True,parents=True)
            out.write_bytes(p.read_bytes())
        command = "import sys; sys.path.insert(0,'.')\n"+example
        subprocess.run([sys.executable,"-I","-B","-c",command],cwd=folder,check=True)
        with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED) as pack:
            for file in sorted(files):
                entry=zipfile.ZipInfo(file)
                entry.compress_type=zipfile.ZIP_DEFLATED
                pack.writestr(entry,(folder/file).read_bytes())
    with zipfile.ZipFile(target) as archive:
        assert set(archive.namelist())==set(files) and archive.testzip() is None
        for k,p in files.items():
            assert archive.read(k)==p.read_bytes()
    print(target,len(files),digest(target))


if __name__=="__main__":
    main()

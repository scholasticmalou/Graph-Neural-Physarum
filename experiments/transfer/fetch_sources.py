"""Acquire immutable public input snapshots in a private local cache. Do not execute the contents."""
from hashlib import sha256
import json
from pathlib import Path
import urllib.request
import zipfile

BASE = Path(__file__).resolve().parents[2]/"archive/genfp_transfer_prep_20261216"
GRID = "https://raw.githubusercontent.com/MATPOWER/matpower/8.0/data/case1888rte.m"
GRID_SHA = "df675cd826bb300e91596795ee3258a70deb81f0329dbc49ccf24c6048668037"
SOURCES = {
    "flow": ("secomb/FlowEstimateV1", "97a45fe9decd6936101c8e4a98a61af14e1b1a53"),
    "greens": ("secomb/GreensV4", "c5177527e5b3a5762cb9a3bb3afcf70a7a8d7a02"),
    "greens_gpu": ("secomb/GreensV4_GPU", "b06947d31de7455fb2138e6bb5ac902559ed9ee1"),
    "thermal": ("AcubeSAT/esatan-models", "18ace5b528854783dd4aba8301add7134c78bf9e"),
    "bloom": ("cerebral-flow-lab/code-microBlooM", "7dbc157ca3d6ef849a9dbce81a2d5ad2e4224043"),
}


def acquire(key, repo, rev):
    url = f"https://codeload.github.com/{repo}/zip/{rev}"
    path = BASE/"sources"/(key+".zip")
    if not path.exists():
        with urllib.request.urlopen(url,timeout=75) as response:
            data = response.read(64_000_001)
        if len(data)>64_000_000:
            raise ValueError("Archive exceeds intake limit")
        path.write_bytes(data)
    with zipfile.ZipFile(path) as z:
        if z.comment.decode()!=rev or z.testzip() is not None:
            raise ValueError(f"Invalid archive for {key}")
    return dict(repository=repo,revision=rev,url=url,size=path.stat().st_size,
                sha256=sha256(path.read_bytes()).hexdigest())


if __name__=="__main__":
    (BASE/"sources").mkdir(exist_ok=True,parents=True)
    src = {key:acquire(key,*v) for key,v in SOURCES.items()}
    grid = BASE/"sources/case1888rte.m"
    if not grid.exists():
        with urllib.request.urlopen(GRID,timeout=45) as response:
            body = response.read(300000)
        if sha256(body).hexdigest()!=GRID_SHA:
            raise ValueError("Unexpected grid input")
        grid.write_bytes(body)
    if sha256(grid.read_bytes()).hexdigest()!=GRID_SHA:
        raise ValueError("Grid input changed")
    src["grid"] = dict(url=GRID,size=grid.stat().st_size,sha256=GRID_SHA)
    (BASE/"sources.json").write_text(json.dumps(src,indent=2)+"\n")
    for k,v in src.items():
        print(k,v["size"],v["sha256"])

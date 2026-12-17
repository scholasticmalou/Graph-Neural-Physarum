"""Install and verify the small, unmodified upstream DiOpt diffusion runtime."""

import hashlib
import importlib
from pathlib import Path
import sys
import tempfile
from urllib.request import urlopen


REVISION = "036ca60d0f64bb080ad450949dae0e5605b460fb"
SOURCE = f"https://raw.githubusercontent.com/wadx2019/diopt/{REVISION}"
BLOBS = {
    "LICENSE": "b3585ddc1fa4bb90017b867b3e19a4e7b564c5f7",
    "helpers.py": "06aab445835dffc9f401920213b264f7235966c2",
    "model.py": "174f3b9667227c2083d5c97f789ae25a4a612969",
    "diffusion.py": "2ce411bfb3a81db8fbf1bf142eb663571d69c474",
    "diffopt.py": "90c89f41f0b5313307a99a233f11d0e645990dc9",
    "q_transform.py": "e321344e94d2238cc9c9f9a2e14f3100c08a3980",
    "method_new.py": "26eb46e811d8ec804d73f158b9b75c0b7095baef",
}
CACHE = Path(__file__).resolve().parents[2] / "_tmp" / f"diopt-{REVISION[:12]}"


def verify(name, data):
    digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    if digest != BLOBS[name]:
        raise ValueError(f"DiOpt upstream blob mismatch for {name}: {digest}")


def fetch(directory=CACHE):
    directory.mkdir(parents=True, exist_ok=True)
    for name in BLOBS:
        path = directory / name
        if path.exists():
            verify(name, path.read_bytes())
            continue
        with urlopen(f"{SOURCE}/{name}", timeout=45) as response:
            data = response.read()
        verify(name, data)
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
            tmp.write(data)
        Path(tmp.name).replace(path)


def load_diffusion(directory=CACHE):
    directory = directory.resolve()
    for name in BLOBS:
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run the DiOpt fetch command first.")
        verify(name, path.read_bytes())
    for module in ("helpers", "model", "diffusion"):
        if module in sys.modules and Path(sys.modules[module].__file__).resolve() != directory / f"{module}.py":
            raise ImportError(f"An unrelated {module} module is already loaded")
    sys.path.insert(0, str(directory))
    try:
        return importlib.import_module("diffusion").Diffusion
    finally:
        sys.path.remove(str(directory))

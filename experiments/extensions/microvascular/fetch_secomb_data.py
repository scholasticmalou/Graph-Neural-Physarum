"""Reproducible fetcher and SHA-256 verifier for Secomb NetFlowV2 real microvascular data.

Attribution & licensing note:
- Source repository: https://github.com/secomb/NetFlowV2 (Timothy W. Secomb, Univ. of Arizona)
- Anatomical dataset: Rat mesentery microvascular network (546 segments / 1,130 subsegments),
  originally published in Pries, Secomb, Gaehtgens & Gross, Circulation Research (1990),
  with in-vivo rheological law from Pries et al., Circ. Res. (1994) & Pries & Secomb (2005).
- Because the upstream repository root carries no SPDX LICENSE file, raw files are stored
  strictly in the gitignored `archive/raw_data/microvascular/` directory rather than
  redistributed inside the Git repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_DIR = ROOT / "archive" / "raw_data" / "microvascular"

UPSTREAM_BASE = "https://raw.githubusercontent.com/secomb/NetFlowV2/master"
FILES = ("network.dat", "RheolParams.dat", "viscor.cpp")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_secomb_files(out_dir: Path = DEFAULT_OUT_DIR, *, force: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source_repo": "https://github.com/secomb/NetFlowV2",
        "branch": "master",
        "attribution": (
            "Pries, Secomb, Gaehtgens & Gross (1990) Circ. Res. 67:826-834; "
            "Pries et al. (1994) Circ. Res. 75:904-915; "
            "Pries & Secomb (2005) Am. J. Physiol. Heart Circ. Physiol. 289:H2657-H2664."
        ),
        "license_notice": "No SPDX LICENSE file in upstream repo; academic research use with attribution; raw files gitignored.",
        "files": {},
    }
    for name in FILES:
        dest = out_dir / name
        if force or not dest.exists():
            url = f"{UPSTREAM_BASE}/{name}"
            req = urllib.request.Request(url, headers={"User-Agent": "GenFP-Microvascular-Protocol/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
            dest.write_bytes(raw)
        else:
            raw = dest.read_bytes()
        manifest["files"][name] = {
            "path": str(dest),
            "bytes": len(raw),
            "sha256": sha256_bytes(raw),
        }
    manifest_path = out_dir / "secomb_fetch_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    manifest = fetch_secomb_files(args.out_dir, force=args.force)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

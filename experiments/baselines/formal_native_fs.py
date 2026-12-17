"""FSNet paper C.1 reproduction using the unmodified 826457d entry point."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "fsnet_author"
DATA = {
    "qp": "799889c2158f35095afe312fa2ef1952733d6aab5d67ad2921a05bc142200ec7",
    "qcqp": "b6b6a116d776ed193a637c98fdc04f17eaebd21247ae4db2921d58fe3c3d0f39",
    "socp": "b5b029fc5bcabe6a6797864163634adad3cd6d7e960f1625bef19c52c66d68c2",
}


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=DATA)
    ap.add_argument("seed", type=int, choices=[2025, 2027, 2029])
    ap.add_argument("--cost", action="store_true")
    args = ap.parse_args()
    tag = f"{args.task}{args.seed}" + ("_cost" if args.cost else "")
    run = ROOT / "native" / tag
    run.mkdir(exist_ok=False, parents=True)
    for d in ["datasets", "configs"]:
        (run / d).symlink_to(SRC / d, target_is_directory=True)
    assert digest(next((SRC / "datasets/convex" / args.task).glob("random*"))) == DATA[args.task]
    assert digest(SRC / "utils/lbfgs.py") == "7a8ae7c2d82621ca24ef615a3d7c810a0103454080ebb25bde07caf280c93a1c"
    cmd = [sys.executable, str(SRC / "main.py"), "--method", "FSNet", "--prob_type", "convex",
           "--prob_name", args.task, "--num_epochs", "2" if args.cost else "100", "--seed", str(args.seed)]
    info = dict(argv=cmd, data=DATA[args.task], cuda=os.environ.get("CUDA_VISIBLE_DEVICES"),
                files={str(f.relative_to(SRC)): digest(f) for f in SRC.rglob("*.py")})
    (run / "config.json").write_text(json.dumps(info, indent=2))
    start = time.monotonic()
    subprocess.run(cmd, cwd=run, check=True)
    results = [*run.rglob("*.pkl"), *run.rglob("*.pt")]
    assert len(results) == 2
    (run / "done.json").write_text(json.dumps(dict(seconds=time.monotonic()-start,
        results={str(f.relative_to(run)): digest(f) for f in results}), indent=2))


if __name__ == "__main__":
    main()

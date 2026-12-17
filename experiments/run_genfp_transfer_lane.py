"""Evaluate frozen linear suites sequentially in a single device process."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import traceback

from run_genfp import main as run_genfp


SUITES = ("sndlib", "ieee", "tokyo")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--suite", choices=SUITES, action="append")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    log_root = args.run_root / "logs"
    parent = args.run_root / "transfer"
    status = 0
    for suite in args.suite or SUITES:
        name = f"{suite}_s{args.seed}"
        out = parent / name
        log = log_root / f"{name}.transfer.log"
        code = log_root / f"{name}.transfer.exit"
        if out.exists() or code.exists():
            raise FileExistsError(f"Transfer outputs already exist for {name}")
        print(f"started {name} on {args.device}", flush=True)
        job = [
            "--domain", "linear", "--suite", suite, "--device", args.device,
            "--checkpoint", str(args.checkpoint), "--out-dir", str(out),
        ]
        if args.smoke:
            job.append("--smoke")
        rc = 0
        with log.open("x", encoding="utf-8") as handle, redirect_stdout(handle), redirect_stderr(handle):
            try:
                run_genfp(job)
            except (Exception, SystemExit):
                traceback.print_exc()
                rc = 1
        with code.open("x", encoding="utf-8") as handle:
            handle.write(f"{rc}\n")
        print(f"exit={rc} {name}", flush=True)
        status |= rc
    return status


if __name__ == "__main__":
    raise SystemExit(main())

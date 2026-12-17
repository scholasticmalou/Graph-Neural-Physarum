"""Launch a named GenFP or historical experiment in a fresh result directory."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
NAME_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}")


def main(argv=None):
    catalog = json.loads((ROOT / "experiments" / "catalog.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list", help="List the research tasks without launching anything")
    commands.add_parser("show", help="Show the selected entry point").add_argument("experiment", choices=catalog)
    run = commands.add_parser("run", help="Run one experiment in a fresh results directory")
    run.add_argument("experiment", choices=catalog)
    run.add_argument("--name", required=True, help="Unique run name within this experiment")
    run.add_argument("--dry-run", action="store_true", help="Print the command without creating a directory or running it")
    argv = list(sys.argv[1:] if argv is None else argv)
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    extra = argv[split + 1:]
    if extra and args.action != "run":
        parser.error("Only run accepts original-script arguments after --")
    if args.action == "list":
        for key, entry in catalog.items():
            print(f"{key}: {entry['description']}")
        return 0

    entry = catalog[args.experiment]
    script = (ROOT / entry["script"]).resolve()
    active = script == ROOT / "experiments" / "run_genfp.py"
    if not script.is_file() or (not active and script.parent != ROOT / "scripts"):
        parser.error("The entry point is missing or is not a registered GenFP or historical script")
    if args.action == "show":
        print(entry["description"])
        print(f"Command: python {entry['script']} {' '.join(entry.get('defaults', []))}".strip())
        print(f"Output argument: {entry['output_flag']}; default launcher destination: results/runs/{args.experiment}/<name>")
        return 0

    if not NAME_RE.fullmatch(args.name):
        parser.error("Run names must contain 1-64 ASCII letters, digits, underscores or hyphens, starting with a letter or digit")
    folder = RUNS / args.experiment / args.name
    if not folder.resolve().is_relative_to(RUNS) or folder.exists():
        parser.error(f"Refusing an existing or redirected run directory: {folder}")
    flag = entry["output_flag"]
    for token in extra:
        key = token.split("=", 1)[0]
        if key == "--" or (key.startswith("--") and flag.startswith(key)):
            parser.error(f"The launcher sets {flag}; omit it from the forwarded arguments")
        if active and key in ("--domain", "--suite", "--with-hanoi"):
            parser.error(f"The experiment ID fixes {key}; omit it from the forwarded arguments")
    output = folder / entry["output_file"] if "output_file" in entry else folder
    command = [sys.executable, str(script), *entry.get("defaults", []), *extra, flag, str(output)]
    if args.dry_run:
        print(json.dumps({"cwd": str(ROOT), "argv": command}, ensure_ascii=False))
        return 0

    folder.parent.mkdir(parents=True, exist_ok=True)
    reservation = folder.with_name(f".{folder.name}.lock")
    try:
        lock = reservation.open("x", encoding="utf-8")
    except FileExistsError:
        parser.error(f"A launcher has already reserved the name: {args.name}")
    with lock:
        pass
    try:
        if folder.exists():
            parser.error(f"Refusing an existing run directory: {folder}")
        if "output_file" in entry:
            folder.mkdir()
        return subprocess.run(command, cwd=ROOT, check=False).returncode
    finally:
        reservation.unlink()


if __name__ == "__main__":
    raise SystemExit(main())

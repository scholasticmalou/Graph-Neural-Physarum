"""Freeze both weights and panel definitions, then execute one blind paired comparison."""
import json
from pathlib import Path
import sys
import subprocess

from .fit_credit import WORK, MODES
from .fit_refresh import ROOT, ARMS
from .prepare_c3 import digest


def lock():
    paths = [Path(__file__), Path("experiments/protocols/GENFP_C3_LOCK_2026-12-17.md")]
    paths.extend(Path(__file__).with_name(m+".py") for m in
                 ("score_refresh","fit_credit","value_credit","refresh_policy",
                  "policy_c3","c3_gate_report","report_c3","decision_audit",
                  "prepare_c3","evaluate_c3","action_space"))
    for name, arms in ((WORK, MODES), (ROOT, ARMS)):
        for arm in arms:
            for seed in (0,1):
                paths.append(name/f"{arm}_{seed}"/"last.pt")
    paths.extend(sorted(Path("runs").glob("*/last.pt")))
    return {str(p): digest(p) for p in paths}


if __name__ == "__main__":
    lockpath = WORK/"lock.json"
    if not lockpath.exists():
        assert not Path("data/confirm.npz").exists()
        with lockpath.open("x") as f:
            json.dump(lock(), f, indent=2)
    assert lock() == json.loads(lockpath.read_text())
    if sys.argv[1]=="launch":
        with (WORK/"verification.log").open("ab") as f:
            child = subprocess.Popen([sys.executable,"-B","-u","-m",__spec__.name,"verify"],
                start_new_session=True,stdin=subprocess.DEVNULL,stdout=f,stderr=f)
        print(child.pid)
    elif sys.argv[1]=="verify":
        for name in ("test","confirm"):
            if not (WORK/name/"done.json").exists():
                subprocess.run([sys.executable,"-B","-u","-m","experiments.coordination.fit_credit",name],
                               check=True)
        assert lock()==json.loads(lockpath.read_text())
        for name in ("valid","test","confirm"):
            subprocess.run([sys.executable,"-B","-m","experiments.coordination.c3_gate_report",
                            str(WORK/name)],check=True)
        print("completed")

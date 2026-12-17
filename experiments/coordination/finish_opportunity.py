"""Finish the existing C3-D lock without rewriting a source, weight or completed run."""
import json
from pathlib import Path
import subprocess
import sys

import torch

from .confirm_opportunity import OUT, record, generate, evaluate, policies
from .opportunity_report import report, compare
from .prepare_c3 import DATA,digest


def resume():
    lock = json.loads((OUT/"lock.json").read_text())
    assert lock==record()
    fresh = generate()
    for label, path in (("valid", DATA/"valid.npz"), ("fresh", fresh)):
        folder = OUT/label
        if not (folder/"done.json").exists():
            evaluate(path, folder, policies(), ["relay","credit","use_post_net","shift"],True)
        status = json.loads((folder/"done.json").read_text())
        assert digest(path)==status["panel"]
        for file,sha in status["files"].items():
            assert digest(folder/file)==sha
        # The locked report expects two parameters. Add the shift control separately.
        report(folder,["relay","credit"])
        compare(folder,["relay","credit"],["now_scale","use_post_net","credit","shift","both","help"])
    assert lock==record()
    (OUT/"finished.json").write_text(json.dumps(dict(lock=digest(OUT/"lock.json"),
        runner=digest(Path(__file__)),fresh=digest(fresh)),indent=2))


if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1:]==["launch"]:
        with (OUT/"continuation.log").open("xb") as f:
            proc = subprocess.Popen([sys.executable,"-B","-u","-m",__spec__.name,"resume"],
                start_new_session=True,stdout=f,stderr=f,stdin=subprocess.DEVNULL)
        print(proc.pid)
    elif sys.argv[1:]==["resume"]:
        resume()

"""Load synthetic thermal classes before the process pool forks (required for unpickling)."""
import os
from pathlib import Path
import sys
import runpy

sys.path.insert(0,os.environ["GENFP_U11"])
import budget_physics
list(budget_physics.tasks())
runpy.run_path(str(Path(__file__).with_name("swap_run.py")),run_name="__main__")

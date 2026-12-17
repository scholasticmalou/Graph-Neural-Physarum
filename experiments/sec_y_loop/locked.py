"""Read the P0 and historical stacks without modifying their source or weights."""
from pathlib import Path
import sys
import json
import os
from time import perf_counter
from multiprocessing import get_context

import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT/"archive/sec_y_loop_20261214"
PLAN = ROOT/"experiments/protocols/GENFP_SEC_Y_LOOP_2026-12-14.md"
P = (ROOT/"archive/absolute_service_20261214").resolve()
OLD = (ROOT/"archive/sec_ppr_20261214").resolve()
PC = ROOT/"archive/path_binding_20261214"
sys.path.insert(0,str(P))

from assess import a,c,u,trial,load,setup,make,digest,e,track_gga_calls,params,topology_keys
from train_absolute import service,cost_loss
import genfp_sec_ppr as sec
from src.hanoi_hydraulics import solve_hazen_williams

def lock(script):
    assert digest(P/"evaluated.json")=="ad9dddc6a399a35cae412de81d06759be99dbb75edbf119c6f2058516d1bd94b"
    assert digest(P/"sealed.json")=="0326cf4bcec1a00963ea89f9b46cc1b72fdfaa59940ab08c002224245c87cb42"
    assert digest(PC/"summary.json")=="c2da80af959a163c2fbccfb1200e73ea0a3db36dbf91d1c64b8f1f495d413920"
    assert trial.check()==e.read(P/"sealed.json")["gate"]
    files = [PLAN,Path(script),Path(__file__),P/"sealed.json",OLD/"sealed.json",
             P/"evaluated.json",P/"assess.py",PC/"summary.json",Path(sec.__file__)]
    return {str(k.name):digest(k) for k in files}

def dump(path,obj):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,allow_nan=False))
    os.replace(temp,path)

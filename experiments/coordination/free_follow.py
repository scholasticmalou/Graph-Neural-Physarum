"""Secondary check: keep the matched first move, then release the paired volume constraint."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import time

import numpy as np
import torch

import fork_transport as ft


@torch.no_grad()
def replay(job):
    torch.set_num_threads(1)
    name, _, source, _ = job
    parent = ft.OUT/source/name
    meta = json.loads(parent.with_suffix(".json").read_bytes())
    f = parent.with_suffix(".npz")
    assert meta["sha"] == ft.sha(f)
    tick = time.monotonic()
    output = ft.OUT/"free"
    path = output/(name+".json")
    if path.exists():
        pin = json.loads(path.read_bytes())
        assert pin["script"]==ft.sha(Path(__file__)) and pin["parent"]==meta["sha"]
        assert pin["sha"]==ft.sha(path.with_suffix(".npz"))
        return name
    models = [ft.load(ft.SERVICE/"models",s,"cpu") for s in (0,1)]
    bill = dict(loaded=0, references=0)
    values = {}
    with np.load(f) as raw:
        for block,ds,task,_,_ in ft.streams(job):
            initial = ds.initial
            start, eq = ft.field(ds,task,initial,True,bill)
            for seed,net in enumerate(models):
                prefix = f"{block}/{seed}/1/"
                first = raw[prefix+"first"]
                proposal, mem, _ = net(eq,ds.chart,initial,None)
                states = []
                for i in range(2):
                    x = torch.from_numpy(first[i])
                    history = ft.write(eq,mem,initial,x)
                    data = []
                    for t in range(1,16):
                        obs, flow = ft.field(ds,task,x,t<15,bill)
                        cost, gap = ft.details(task,obs,start)
                        ok = gap.amax(1)<=flow.service.tolerance
                        data.append(torch.stack([cost,ok.double(),gap.amax(1)],-1))
                        if t<15:
                            x,history,_ = net(flow,ds.chart,x,history)
                    states.append(torch.stack(data,1).numpy())
                track = np.stack(states)
                np.testing.assert_allclose(track[:,:,0,0],raw[prefix+"cost"][:,:,1],rtol=1e-8,atol=1e-9)
                np.testing.assert_array_equal(track[:,:,0,1],raw[prefix+"ok"][:,:,1])
                values[prefix+"track"] = track
    np.savez_compressed(path.with_suffix(".npz"), **values)
    path.write_text(json.dumps(dict(bill=bill,script=ft.sha(Path(__file__)),parent=meta["sha"],
                                    seconds=time.monotonic()-tick,sha=ft.sha(path.with_suffix(".npz")))))
    return name


if __name__=="__main__":
    ft.INPUT,ft.SERVICE = map(Path,sys.argv[1:])
    (ft.OUT/"free").mkdir(exist_ok=True)
    jobs = sorted(ft.tasks(False),key=lambda j:-j[1].stat().st_size)
    with ProcessPoolExecutor(9) as pool:
        for name in pool.map(replay,jobs):
            print(name,flush=True)

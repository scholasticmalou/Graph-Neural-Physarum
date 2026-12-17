"""Pipeline a single immutable CDU restart image with the next training cycle."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import io
from pathlib import Path
from unittest.mock import patch

import torch


class Exports:
    """Only intercept the two redundant latest exports in the pinned main loop."""
    def __init__(self):
        self.latest={}

    def __getattr__(self,name):
        return getattr(torch,name)

    def save(self,obj,path):
        name=Path(path).name
        if name in ("primal_model.pt","dual_model.pt"):
            assert name not in self.latest
            self.latest[name]=(obj,path)
        else:
            torch.save(obj,path)

    def finish(self,last):
        assert set(self.latest)=={"primal_model.pt","dual_model.pt"}
        if last:
            for obj,path in self.latest.values():
                torch.save(obj,path)
        self.latest.clear()


def encode(state):
    # state_dict contains live tensor views. Only bytes may leave the training thread.
    buf=io.BytesIO()
    torch.save(state,buf)
    return buf.getvalue()


def commit(path,payload,publish,fields):
    tmp=path.with_suffix(".partial")
    if tmp.write_bytes(payload)!=len(payload):
        raise OSError("Incomplete CDU checkpoint")
    tmp.replace(path)
    publish(**fields)


@contextmanager
def pipelined(strict):
    original_author,atomic,status=strict.author,strict.atomic,strict.status
    pending=None
    image=None
    exports=Exports()

    def barrier():
        nonlocal pending
        if pending is not None:
            task,pending=pending,None
            task.result()

    def capture(path,obj):
        nonlocal image
        if path!=strict.CHECK:
            return atomic(path,obj)
        assert image is None and pending is None
        image=(obj["next_cycle"],encode(obj))

    def publish(**row):
        nonlocal pending,image
        if row["stage"] not in ("training","trained"):
            return status(**row)
        assert image is not None and image[0]==row["completed"]
        pending=worker.submit(commit,strict.CHECK,image[1],status,row)
        image=None
        if row["stage"]=="trained":
            barrier()

    def author():
        args,main=original_author()
        ns=main.__globals__
        original_finish=ns["finish"]

        def finish(trainer,mult,best,cycle,loss,path):
            barrier()
            exports.finish(cycle==args.num_cycles-1)
            original_finish(trainer,mult,best,cycle,loss,path)

        ns.update(torch=exports,finish=finish)
        return args,main

    with ThreadPoolExecutor(max_workers=1) as worker, patch.multiple(
            strict,author=author,atomic=capture,status=publish):
        try:
            yield
        finally:
            barrier()

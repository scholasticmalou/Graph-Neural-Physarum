"""Checked handoff from the pinned CDU driver at a complete, durable cycle boundary."""
import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import signal
import sys
import time
import traceback
import torch

from cdu_accel import strict,p
from cdu_ordered_messages import ordered

OUT=strict.OUT
SPEED=OUT/"speed"
CHECK=strict.CHECK


def verify():
    assert __debug__ and os.environ["CUBLAS_WORKSPACE_CONFIG"]==":4096:8"
    assert os.environ["CUDA_LAUNCH_BLOCKING"]=="0" and torch.cuda.device_count()==1
    v=strict.info(SPEED/"fused.json")
    assert v["stamp"]==strict.checked_inputs()==strict.info(OUT/"gate.json")["stamp"]
    for name,pin in v["files"].items():
        assert pin==p.sha(Path(__file__).with_name(name+".py"))
    assert p.sha(SPEED/"before.pt")==v["checkpoint"]
    assert all(t["forward"]==0 and t["backward"]==0 for t in v["kernel"])
    for mode in ("dual","primal"):
        d=v[mode]
        assert d["passed"] and all(z["absolute"]==0 for z in d["errors"].values()),mode
        assert d["seconds"][-1]<d["baseline"][-1]
    return v["stamp"]


def take_over(pid,after,stamp):
    # Never signal a different process or release the GPU without a verified restart.
    proc=Path(f"/proc/{pid}")
    assert proc.stat().st_uid==os.getuid()
    start=(proc/"stat").read_text().split()[21]
    handle=os.pidfd_open(pid) if hasattr(os,"pidfd_open") and hasattr(signal,"pidfd_send_signal") else None
    try:
        while True:
            status=strict.info(OUT/"status.json")
            assert status["stage"]=="training" and status["pid"]==pid
            assert status["gpu"]==os.environ["CUDA_VISIBLE_DEVICES"]
            args=Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\0").split(b"\0")
            assert Path(os.fsdecode(args[-1])).resolve()==Path(strict.__file__).resolve()
            if status["completed"]>=after:
                break
            time.sleep(.35)
        backup=SPEED/("cycle_%04d.pt"%status["completed"])
        if not backup.exists():
            os.link(CHECK,backup)
        snap=torch.load(backup,map_location="cpu",weights_only=False)
        assert snap["stamp"]==stamp and snap["next_cycle"]==status["completed"]
        assert os.path.samefile(CHECK,backup)
        assert strict.info(OUT/"status.json")==status
        strict.atomic(SPEED/"handoff.json",dict(old=status,checkpoint=p.sha(backup),
                      new_driver=p.sha(__file__),gate=p.sha(SPEED/"fused.json"),utc=strict.now()))
        if handle is not None:
            signal.pidfd_send_signal(handle,signal.SIGTERM)
        else:
            assert (proc/"cmdline").read_bytes().rstrip(b"\0").split(b"\0")==args
            assert (proc/"stat").read_text().split()[21]==start
            os.kill(pid,signal.SIGTERM)
        print("Handoff from committed cycle",status["completed"],flush=True)
    finally:
        if handle is not None:
            os.close(handle)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--replace",type=int)
    parser.add_argument("--after",type=int,default=0)
    args=parser.parse_args()
    stamp=verify()
    if args.replace is not None:
        take_over(args.replace,args.after,stamp)
    with (OUT/"lock").open("a") as guard:
        for _ in range(300):
            try:
                fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(.1)
        else:
            raise RuntimeError("Training lock held")
        assert CHECK.is_file()
        for _ in range(120):
            free,total=torch.cuda.mem_get_info()
            if free>.94*total:
                break
            time.sleep(.25)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        strict.atomic(SPEED/"active.json",dict(pid=os.getpid(),driver=p.sha(__file__),utc=strict.now(),
                      gate=p.sha(SPEED/"fused.json"),deterministic=True,device=os.environ["CUDA_VISIBLE_DEVICES"]))
        with ordered():
            strict.launch()


if __name__=="__main__":
    with (SPEED/"accelerated.log").open("a",buffering=1) as stream:
        sys.stdout=sys.stderr=stream
        try:
            main()
        except BaseException:
            traceback.print_exc()
            strict.atomic(SPEED/f"failure_{os.getpid()}.json",dict(pid=os.getpid(),utc=strict.now(),error=traceback.format_exc()))
            raise

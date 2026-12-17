"""Run the verified CDU accelerator with one checkpoint in flight, at most."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import sys
import time
import traceback

import numpy as np
import torch

import cdu_accel_run as previous
from cdu_accel_run import strict,p,SPEED,OUT,CHECK,ordered
import cdu_checkpoint as writer


def identical(a,b):
    assert type(a) is type(b)
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            identical(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        for left,right in zip(a,b,strict=True):
            identical(left,right)
    elif isinstance(a,torch.Tensor):
        assert a.dtype==b.dtype and torch.equal(a,b)
    elif isinstance(a,np.ndarray):
        assert a.dtype==b.dtype and np.array_equal(a,b)
    else:
        assert a==b


def check_io():
    # Exercise the writer on the real (CPU-mapped) 76-cycle snapshot in isolation.
    source=SPEED/"cycle_0076.pt"
    assert p.sha(source)==strict.info(SPEED/"handoff.json")["checkpoint"]
    state=torch.load(source,map_location="cpu",weights_only=False)
    test=SPEED/"io_probe.pt"
    seen=[]
    writer.commit(test,writer.encode(state),lambda **v:seen.append(v),dict(cycle=76))
    loaded=torch.load(test,map_location="cpu",weights_only=False)
    assert seen==[dict(cycle=76)] and state.keys()==loaded.keys()
    identical(state,loaded)
    test.unlink()
    return dict(driver=p.sha(__file__),writer=p.sha(writer.__file__),
                gate=p.sha(SPEED/"fused.json"),source=p.sha(source),roundtrip=True)


def handoff(pid,stamp,proof):
    active=strict.info(SPEED/"active.json")
    assert active["pid"]==pid and active["driver"]==p.sha(previous.__file__)
    assert active["gate"]==proof["gate"] and active["device"]==os.environ["CUDA_VISIBLE_DEVICES"]
    proc=Path(f"/proc/{pid}")
    args=(proc/"cmdline").read_bytes()
    fields=args.rstrip(b"\0").split(b"\0")
    assert proc.stat().st_uid==os.getuid() and len(fields) in (4,8)
    assert fields[1:3]==[b"-B",b"-u"] and Path(os.fsdecode(fields[3])).resolve()==Path(previous.__file__).resolve()
    start=(proc/"stat").read_text().split()[21]
    current=strict.info(OUT/"status.json")["completed"]
    while True:
        row=strict.info(OUT/"status.json")
        assert row["pid"]==pid and row["gpu"]==active["device"] and row["stage"]=="training"
        n=row["completed"]
        if n>current and n%25!=0:
            break
        time.sleep(.1)
    backup=SPEED/f"io_cycle_{n:04d}.pt"
    os.link(CHECK,backup)
    snap=torch.load(backup,map_location="cpu",weights_only=False)
    assert snap["stamp"]==stamp and snap["next_cycle"]==n
    receipt=dict(old=row,checkpoint=p.sha(backup),utc=strict.now(),**proof)
    strict.atomic(SPEED/"io_handoff.json",receipt)
    assert strict.info(OUT/"status.json")==row and os.path.samefile(CHECK,backup)
    assert (proc/"cmdline").read_bytes()==args and (proc/"stat").read_text().split()[21]==start
    os.kill(pid,signal.SIGTERM)
    print("Committed cycles before checkpoint pipelining:",n,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--replace-accelerated",type=int)
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args()
    stamp=previous.verify()
    proof=check_io()
    if args.check_only:
        print(proof,flush=True)
        return
    if args.replace_accelerated:
        handoff(args.replace_accelerated,stamp,proof)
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
        strict.atomic(SPEED/"io_active.json",dict(pid=os.getpid(),utc=strict.now(),**proof))
        with ordered(),writer.pipelined(strict):
            strict.launch()


if __name__=="__main__":
    with (SPEED/"io.log").open("a",buffering=1) as stream:
        sys.stdout=sys.stderr=stream
        try:
            main()
        except BaseException:
            traceback.print_exc()
            strict.atomic(SPEED/f"io_failure_{os.getpid()}.json",dict(utc=strict.now(),error=traceback.format_exc()))
            raise SystemExit(1)

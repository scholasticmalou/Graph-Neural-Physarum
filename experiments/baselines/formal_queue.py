"""Score remaining frozen linear fits with bounded CPU concurrency, never re-fit completed jobs."""
from pathlib import Path
import sys
import subprocess
import time
import json
from concurrent.futures import ThreadPoolExecutor

TASKS=("suite_h1","suite_b_fullcover","suite_gamma1_5")
JOBS=[(t,m,s) for m in ('fs','pi','np') for t in TASKS for s in range(5)]


def run(job):
    t,m,s=job
    folder=Path(t)/(m+str(s))
    status=json.loads((folder/"done.json").read_text())
    assert status.get("tag","linear_free")==t and status["method"]==m and status["seed"]==s
    cmd=([sys.executable,"formal_suites.py",t,"evaluate",m,str(s)] if t!="linear_free" else
         [sys.executable,"formal_linear.py",m,str(s),"evaluate","--uncapped"])
    with (folder/"evaluation.log").open("a") as out:
        proc=subprocess.run(cmd,
                            stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT)
    passed=proc.returncode==0 and (folder/"frozen.json").exists()
    print("complete" if passed else "error",folder,flush=True)
    return passed


def main():
    jobs=JOBS if len(sys.argv)==1 else [(t,"fsbox",s) for t in ("linear_free",*TASKS) for s in range(5)]
    pending=list(jobs)
    active={}
    failed=[]
    last=time.monotonic()
    with ThreadPoolExecutor(6) as pool:
        while pending or active:
            for item,f in list(active.items()):
                if f.done():
                    if not f.result():
                        failed.append(item)
                    del active[item]
                    last=time.monotonic()
            for job in pending.copy():
                t,m,s=job
                folder=Path(t)/(m+str(s))
                if (folder/"frozen.json").exists():
                    pending.remove(job)
                elif (folder/"done.json").exists() and len(active)<6:
                    active[job]=pool.submit(run,job)
                    pending.remove(job)
                    last=time.monotonic()
            if time.monotonic()-last>3600:
                raise TimeoutError(str(pending))
            if active or pending:
                time.sleep(8)
    assert not failed,failed
    assert all(Path(t,m+str(s),"frozen.json").is_file() for t,m,s in jobs)
    print("complete:",len(jobs),"frozen runs")


if __name__=="__main__":
    main()

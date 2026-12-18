"""Bounded tasks; evaluate public packets only after both seeds have finished."""
import sys
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def run(args):
    phase,kind,seed=args
    with (ROOT/f'{kind}_{seed}_{phase}.log').open('a') as f:
        result=subprocess.run([sys.executable,'-B','-u',str(ROOT/'u1_transport.py'),
                               sys.argv[1],phase,kind,str(seed)],stdout=f,stderr=subprocess.STDOUT)
    result.check_returncode()
    print(phase,kind,seed,flush=True)


if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=6) as pool:
        for phase in ('fit','eval'):
            list(pool.map(run,[(phase,k,i) for k in ('power','micro','function') for i in range(2)]))

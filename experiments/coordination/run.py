"""Reproduce in a fresh copy of this directory on lab, or verify the existing result."""
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = Path('/mnt/data01/Zhangxuheng')
WATER = BASE/'bioai_formal_20261214_NfCt8K'
MICRO = BASE/'bioai_micro_o_20261214_Fnb3zb'
LEGACY = BASE/'bioai_auth_20261213_O9RtOD'
LABELS = ['micro']+[split+str(s) for s in (0,1) for split in ('id','ood','normal_id','normal_ood')]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def launch(script,label,arg=None):
    is_micro = script=='freeze.py' and arg=='micro'
    roots = [MICRO,LEGACY,LEGACY/'experiments'] if is_micro else [WATER,WATER/'experiments',MICRO]
    roots += [LEGACY/k for k in ('.','experiments','direct/experiments','cond/experiments',
                                  'prev/experiments','ref/experiments','ref/e12/experiments')]
    env = dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,roots)),CUDA_VISIBLE_DEVICES='',
               OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
               PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
    cmd = [sys.executable,str(HERE/script)]
    if arg:
        cmd.append(arg)
    with (HERE/(label+'.log')).open('x') as log:
        subprocess.run(cmd,cwd=LEGACY if is_micro else WATER/'wa',env=env,
                       stdout=log,stderr=subprocess.STDOUT,check=True)


def reproduce():
    if any((HERE/k).exists() for k in ('frozen','moves','report','gates.log')):
        raise FileExistsError('Use a fresh copy of the seven scripts, without archived output.')
    launch('preview.py','gates')
    def batch(label):
        launch('freeze.py',label,label)
        launch('audit.py','check_'+label,label)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(batch,LABELS))
    launch('large.py','large')
    launch('summarize.py','summary')
    launch('contrast.py','contrast')


def verify():
    report = HERE/'report'
    md = read(report/'summary.json')
    aux = read(report/'contrast.json')
    assert sha(HERE/'summarize.py')==md['script'] and sha(HERE/'contrast.py')==aux['code']
    assert 'GATES PASS' in (HERE/'gates.log').read_text()
    assert 'VERIFIED 830 22163' in (HERE/'summary.log').read_text()
    assert 'VERIFIED 7200' in (HERE/'contrast.log').read_text()
    for k,h in {**md['outputs'],**aux['files']}.items():
        assert sha(report/k)==h,k
    frozen = {}
    for k in LABELS:
        f = read(HERE/'frozen'/(k+'.json'))
        assert sha(HERE/'freeze.py')==f['code']
        for row in f['runs']:
            assert sha(HERE/'frozen'/row['file'])==row['sha']
            assert row['drift']<1e-10
            frozen[row['file']] = row['sha']
    assert len(frozen)==70
    for k in LABELS+['large']:
        path = HERE/'moves'/(k+'.json')
        assert sha(path)==md['sources'][path.name]
        f = read(path)
        assert f['physics']==sha(HERE/'preview.py') and f['analysis']==sha(HERE/'audit.py')
        for row in f['runs']:
            assert sha(path.parent/row['file'])==row['sha']
            if k!='large':
                assert row['source']==frozen[Path(row['file']).with_suffix('.pt').name]
            else:
                assert f['script']==sha(HERE/'large.py')
    with (report/'paths.csv').open() as f:
        paths = list(csv.DictReader(f))
    assert len({r['id'] for r in paths})==830
    for k,n,ok in [('nominal',160,160),('wide',160,124),('tight',160,152),('N352',64,4),
                   ('ood_42',32,14),('id_24',48,42),('event',158,9),('equal_pressure_24',48,39)]:
        rows = [r for r in paths if r['task']==k]
        assert len(rows)==n and sum(r['last']=='True' for r in rows)==ok
    with (report/'directions.csv').open() as f:
        wide = [r for r in csv.DictReader(f) if r['task']=='wide']
    assert len(wide)==401 and sum(r['sec_win']=='True' for r in wide)==388
    with (report/'performance.csv').open() as f:
        table = {r['group']:r for r in csv.DictReader(f) if r['sample']=='actual' and r['arm']=='sec'}
    for k,n,hits,fp in [('water',114,110,5),('micro',1985,1985,0),('large',315,315,26)]:
        row = table[k]
        assert (int(row['loss']),int(row['caught']),int(row['false']))==(n,hits,fp)
    print('PASS: 70 replay batches; 86 preview batches; 830 paths; 22163 transitions and probes')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Verification requires assertions')
    if sys.argv[1:]==['reproduce']:
        reproduce()
    elif sys.argv[1:]!=['verify']:
        raise SystemExit('run.py reproduce | verify')
    verify()

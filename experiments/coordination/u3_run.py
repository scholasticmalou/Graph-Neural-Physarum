"""Reuse the sealed U1 loops, with explicit run-local bindings and separate output."""
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import subprocess
import torch
import u1_matrix as mx
import u1_train as lp
from src.genfp.aligned import AlignedPolicy
from src.genfp.coordination import ResourcePolicy

ROOT=Path(__file__).resolve().parent
base_lp=mx.lp
base_radio=mx.wireless


def ray(*args):
    f,y=base_lp(*args)
    f.cost_slope=torch.zeros_like(f.stock)
    f.present=f.pull
    return f,y


def air(h,x,*args):
    f,y=base_radio(h,x,*args)
    own=h.diagonal(dim1=1,dim2=2)
    g=h-torch.diag_embed(own)
    den=1+mx.mv(g,x)
    f.cost_slope=mx.mv(g.mT,(own*x/(den+own*x))/den)-own/(den+own*x)
    f.present=f.pull
    return f,y


def implicit(base):
    def wrap(ds,x,eq):
        f,grad=base(ds,x,eq)
        f.cost_slope=grad-(grad*x).sum(1,True)
        def present(w):
            r=eq.response
            a=eq.service.pull(r,w,eq.state,eq.state)*r.multiplier*r.positive
            return a-(a*x).sum(1,True)
        f.present=present
        return f,grad
    return wrap


def signature():
    return {f.name:lp.sha(f) for f in (ROOT/'src/genfp/aligned.py',Path(__file__))}


def configure(stack,module,folder,cls=AlignedPolicy):
    def bind(key,value):
        stack.enter_context(patch.object(module,key,value))
    bind('ResourcePolicy',cls)
    if module is lp:
        pin=lp.code()+list(signature().values())
        bind('ROOT',folder)
        bind('code',lambda:pin)
        stack.enter_context(patch.object(mx,'lp',ray))
    else:
        pin={**module.header(),**signature()}
        bind('OUT',folder)
        bind('header',lambda:pin)
        bind('frame',implicit(module.frame))


def launch(argv,folder,kind,i):
    with (folder/f'{kind}_{i}_{argv[3]}.log').open('a') as f:
        subprocess.run([sys.executable,'-B','-u',*argv[:4],kind,str(i)],stdout=f,stderr=subprocess.STDOUT,check=True)
    print(kind,i,argv[3],flush=True)


def main(argv,cls=AlignedPolicy):
    torch.set_num_threads(1)
    folder=Path(argv[1])
    target,phase=argv[2:4]
    with ExitStack() as stack:
        if target=='lp':
            configure(stack,lp,folder,cls)
            if phase=='gate':
                result={d:lp.gate(d) for d in ('cpu','cuda')}
                print(result)
                (folder/'lp_gate.json').write_text(json.dumps(dict(code=lp.code(),result=result)))
            elif phase=='pair':
                with ThreadPoolExecutor(max_workers=2) as pool:
                    list(pool.map(lambda i:launch(argv[:3]+['train'],folder,'lp',i),range(2)))
                lp.evaluate()
            elif phase=='train':
                for task in lp.TASKS:
                    lp.fit(task,int(argv[5]))
            elif phase=='eval':
                lp.evaluate()
        else:
            import u1_transport as tr
            tr.mi.BASE=Path(target)/'split'
            configure(stack,tr,folder,cls)
            if phase=='gate':
                tr.gate()
            elif phase=='pair':
                with ThreadPoolExecutor(max_workers=6) as pool:
                    for part in ('fit','eval'):
                        list(pool.map(lambda z:launch(argv[:3]+[part],folder,*z),
                                      [(k,i) for k in argv[4:] for i in range(2)]))
            elif phase=='fit':
                tr.fit(argv[4],int(argv[5]))
            elif phase=='eval':
                tr.evaluate(argv[4],int(argv[5]))


if __name__=='__main__':
    main(sys.argv)

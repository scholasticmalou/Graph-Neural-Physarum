"""Post-freeze independent LP scale check with fixed prices and primal-dual certificates."""
import sys
from pathlib import Path
import json
import numpy as np
import torch
import u3_run as run
from experiments.baselines.lp_admission import certified,prices,upstream
from experiments.baselines.lp_panels import fingerprint,dataset

@torch.no_grad()
def evaluate(root):
    torch.set_num_threads(1)
    run.mx.lp=run.ray
    models={}
    for name in run.lp.TASKS:
        for seed in range(2):
            f=root/f'{name}_{seed}.pt'
            assert run.lp.sha(f)==json.loads(f.with_suffix('.json').read_text())['sha']
            saved=torch.load(f,weights_only=True,map_location='cpu')
            assert len(saved['log'])==8 and saved['code']==run.lp.code()+list(run.signature().values())
            model=run.AlignedPolicy().double()
            model.load_state_dict(saved['weights'])
            models[name,seed]=model
    seen={fingerprint(a) for t in run.lp.TASKS for s in ('train','valid','eval') for a,x in dataset(t,s)}
    assert len(seen)==10400
    generate=upstream('helper.py','gen_gen_lp')
    np.random.seed(18121803)
    result={}
    for n in [70,140]:
        block=np.zeros((100,n,n))
        size=np.random.randint(n*5//7,n+1,(100,2))
        ids=[]
        refs=[]
        for i,(r,c) in enumerate(size):
            a=generate(c,r,.6).numpy()
            key=fingerprint(a.astype(np.float64))
            assert key not in seen
            seen.add(key)
            ids.append(key)
            block[i,:r,:c]=a
        result[f'ids_{n}']=ids
        for name in run.lp.TASKS:
            pack=name=='packing'
            sign=1 if pack else -1
            values=[]
            for i,(r,c) in enumerate(size):
                a=block[i,:r,:c]
                x,y,violation,duality=certified(a,pack)
                fixed=list(prices(a,pack))[-1][1]
                values.append([x.sum(),violation,duality,sign*(1-fixed.sum()/x.sum())])
            values=np.array(values)
            inputs=run.lp.tensors(block,size,'cpu',pack)
            key=f'{name}_{n}'
            report={'ref':values.tolist()}
            for mode in ['full','anonymous','fixed']:
                for seed in range(1 if mode=='fixed' else 2):
                    g,_=run.lp.quality(models[name,seed],inputs,values[:,0],mode)
                    report[f'{mode}_{seed}']=g.tolist()
                    print(key,mode,seed,g.min(1).mean(),values[:,3].mean(),int((g.min(1)<values[:,3]).sum()))
            result[key]=report
    (root/'fresh.json').write_text(json.dumps(result,allow_nan=False))

if __name__=='__main__':
    evaluate(Path(sys.argv[1]))

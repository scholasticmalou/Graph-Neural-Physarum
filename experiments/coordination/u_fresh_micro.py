"""Frozen independent paired formation and occlusion check using the deployable API."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from src.genfp.aligned import AlignedPolicy
from src.genfp.resource_frames import transport
from src.genfp import Task
import u1_transport as tr
from experiments.baselines.service_metrics import numerical


def trace(ds,task,model):
    x=ds.initial
    s=None
    positions=[x]
    for t in range(15):
        o=ds.observe(x,reference=False)
        frame,_=transport(ds,x,task.policy_input(o))
        x,s,_=model(frame,s)
        positions.append(x)
    return torch.stack(positions)


def summarize(ds,task,path):
    result=[]
    for i,x in enumerate(path):
        ds.chart.require_feasible(x)
        o=ds.observe(x,reference=False)
        if not i:
            first=o
        cost,m,success=task.score(o,first)
        result.append(torch.stack([cost,m,success],1))
    return torch.stack(result,1).numpy()


@torch.no_grad()
def evaluate(folder,size,n):
    torch.set_num_threads(1)
    mi=tr.mi
    g=mi.mv.generate_synthetic_microvascular_dataset(num_graphs=n,n_min=size,n_max=size,seed=18200000+size)
    source=mi.micro_group(g)
    keys=[mi.identity(mi.topology(g,i)) for i in range(n)]
    assert len(set(keys))==n
    for split in ['micro_train','micro_val']:
        old=mi.mv.MicrovascularBatch(**mi.unpack(split)['batch'])
        for i in range(old.batch_size):
            assert mi.identity(mi.topology(old,i)) not in keys
    jobs=torch.load(tr.tr.TASKS/'public/tasks.pt',weights_only=True,map_location='cpu')
    for packet in jobs.values():
        if packet['kind']=='micro':
            for sample in packet['blocks'].values():
                old=mi.mv.MicrovascularBatch(**sample['inputs']['batch'])
                for i in range(old.batch_size):
                    assert mi.identity(mi.topology(old,i)) not in keys
    nets={}
    for seed in range(2):
        f=folder/f'micro_{seed}.pt'
        assert tr.sha256_file(f)==json.loads(f.with_suffix('.json').read_text())['sha']
        net=AlignedPolicy().double()
        net.load_state_dict(torch.load(f,weights_only=True)['weights'])
        nets[str(seed)]=net
    record=dict(ids=keys,count=source['count'].numpy())
    for label,ids,slot,flag in [('D',torch.arange(n),0,False),('N',torch.arange(n),0,True),
                                ('event',(source['count']>0).nonzero().flatten(),1,False)]:
        ds,_=mi.micro(source,ids,torch.full_like(ids,flag,dtype=torch.bool),torch.full_like(ids,slot))
        task=Task(recovery=bool(slot))
        for method in ['MD','0','1']:
            path=numerical(ds,task,16,False)[0] if method=='MD' else trace(ds,task,nets[method])
            rows=summarize(ds,task,path)
            assert np.isfinite(rows).all()
            record[label+'_'+method]=rows
            print(size,label,method,len(ids),int(rows[:,:,2].max(1).sum()),flush=True)
    np.savez_compressed(folder/f'fresh_{size}.npz',**record)


if __name__=='__main__':
    tr.mi.BASE=Path(sys.argv[1])/'split'
    evaluate(Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))

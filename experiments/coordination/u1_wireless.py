"""Check that the unified actor can directly consume historical wireless weights."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from src.genfp.coordination import ResourcePolicy
from u1_matrix import wireless
from c5_sync import inputs,model,digest
from experiments.coordination.wireless_external import score


def run(net,h,p,arm):
    points=[p]
    state=None
    for _ in range(15):
        f,_=wireless(h,p)
        p,state,_=net(f,state,ablation=arm)
        points.append(p)
    return torch.stack(points,1)


def main(old):
    torch.set_num_threads(1)
    root=Path(__file__).resolve().parent
    lock=inputs()
    gate=json.loads((old/'gate.json').read_text())
    assert digest(Path('held/draws.npz'))==gate['panel']
    data=np.load("held/draws.npz")
    h,x=data["h"][data["ids"]],data["p"]
    net=ResourcePolicy().double()
    results={}
    for device in ('cpu','cuda'):
        net.to(device)
        net.load_state_dict(model(0,device,lock).state_dict())
        g,p=[torch.from_numpy(v[:16]).to(device) for v in (h,x)]
        net.zero_grad()
        path=run(net,g,p,'full')
        path.mean().backward()
        assert torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)>0
        with torch.no_grad():
            idx=torch.cat([torch.randperm(50),50+torch.randperm(50)]).to(device)
            z=run(net,g[:,idx][:,:,idx],p[:,idx],'full')
            torch.testing.assert_close(z,path[:,:,idx],rtol=1e-8,atol=1e-9)
    with torch.no_grad():
        for seed in (0,1):
            net.load_state_dict(model(seed,'cuda',lock).state_dict())
            for arm in ('full','no_history','anonymous','fixed','zero'):
                y=run(net,torch.from_numpy(h).cuda(),torch.from_numpy(x).cuda(),arm).cpu().numpy()
                results[f'{arm}_{seed}']=score(h,y)
                if arm in ('full','no_history','fixed'):
                    prefix='rule_0' if arm=='fixed' else f'net_{seed}'
                    path=old/f'B_{prefix}_{int(arm!="no_history")}.npy'
                    assert digest(path)==gate['models'][path.stem]
                    ref=np.load(path)
                    print(seed,arm,abs(ref-y).max(),flush=True)
                    np.testing.assert_allclose(ref,y,atol=1e-9,rtol=1e-9)
                if arm=='full':
                    torch.save(net.state_dict(),root/f'wireless_{seed}.pt')
    np.savez_compressed(root/'wireless.npz',**results)


if __name__=='__main__':
    main(Path(sys.argv[1]))

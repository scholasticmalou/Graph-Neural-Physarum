"""Audit the pre-repair FSNet prediction without feeding its score back to the model."""
from pathlib import Path
import sys
import torch
from formal_water_score import lock, t, comp, PANEL, sha256_file, metric, batch_fingerprint, _write_json


@torch.no_grad()
def raw(m,g,x,adapter):
    c=adapter.coordinates(g)
    top=t.prepare_topology(g)
    v=m(g,c,top,x)
    raw=x.masked_fill(~top.edge_mask,1.).log()+3*v.tanh()
    return t.fs.water_shares(raw,c)


@torch.no_grad()
def audit(s):
    torch.set_num_threads(1)
    m,sha=lock("fs",s)
    folder=Path('test')
    assert sha256_file(folder/"seal.json")==PANEL
    result=[]
    for panel in ("id","ood","normal_id","normal_ood"):
        keys=t.read(folder/"seal.json")[panel]["keys"]
        rows={}
        for h in (0,1):
            for j in range(0,len(keys),8):
                for task,batch in comp.inputs(panel,h,j,True,folder=folder).items():
                    _,g,_,x,_=batch
                    for i in range(8):
                        sl=slice(i,i+1)
                        sub=g.slice(sl)
                        init=x[sl]
                        y=raw(m,sub,init,t.ADAPTER)
                        result.append(dict(task=task,key=keys[i+j],head=h,seed=s,
                            graph=batch_fingerprint(sub),**metric(sub,t.ADAPTER,y)))
    assert len(result)==240
    _write_json(Path("eval")/f"raw{s}.json",dict(weights=sha,rows=result))
    print("raw",s,[(k,sum(r["ok"] for r in result if r["task"]==k)) for k in ('nominal','tight','wide')])


if __name__=="__main__":
    audit(int(sys.argv[1]))

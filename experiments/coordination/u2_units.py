"""Same simplex task: represent slack in pre-scaling load units throughout."""
import sys
from pathlib import Path
import json
from unittest.mock import patch
import torch
import u1_train as fit
import u1_matrix as matrix

base=matrix.lp
root=Path(sys.argv[1]) if __name__=='__main__' else None
old_code=fit.code


def load_coordinates(a,rows,cols,x,sign):
    obs,y=base(a,rows,cols,x,sign)
    scale=1/y.sum(1,True)
    pull=obs.pull
    obs.margin=obs.margin*scale
    obs.deficit=obs.deficit*scale
    obs.response=obs.response*scale
    obs.pull=lambda w:scale*pull(w)
    return obs,y


if __name__=='__main__':
    torch.set_num_threads(1)
    signature=old_code()+[fit.sha(Path(__file__))]
    with patch.object(fit,'ROOT',root),patch.object(fit,'code',lambda:signature),patch.object(matrix,'lp',load_coordinates):
        if sys.argv[2]=='gate':
            result={d:fit.gate(d) for d in ('cpu','cuda')}
            print(result)
            (root/'lp_gate.json').write_text(json.dumps(dict(code=signature,result=result)))
        elif sys.argv[2]=='train':
            for task in fit.TASKS:
                fit.fit(task,int(sys.argv[3]))
        elif sys.argv[2]=='eval':
            fit.evaluate()

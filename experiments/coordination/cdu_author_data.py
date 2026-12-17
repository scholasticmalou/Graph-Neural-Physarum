"""Generate the published wireless script's splits, with a parity-gated T=1 speedup."""
import ast
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from experiments.coordination.wireless_external import UP,sha,panel
from experiments.coordination.wireless_cdu_preflight import NOISE,PM
from core import channel,data_gen

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"archive/genfp_cdu_full_20261217"
DATA=OUT/"data"
SEED=1357531
SPLITS={"train":2048,"valid":128,"test":128}


def bulk(m,n):
    # At t=0, all Doppler phases are zero. Preserve i,j,theta,theta_p draw order
    # and the author's left-to-right complex sum over the 25 sinusoids.
    phase=np.random.uniform(0,1,(m,n,2,25))*2*np.pi
    cs=np.cos(phase[:,:,0,:])+1j*np.sin(phase[:,:,1,:])
    return (sum(cs.transpose(2,0,1))/np.sqrt(25))[:,:,None]


def faster():
    source=channel.__file__
    tree=ast.parse(Path(source).read_bytes())
    fn,=[node for node in tree.body if isinstance(node,ast.FunctionDef)
         and node.name=="create_channel_matrix_over_time"]
    loop,=[x for x in fn.body if isinstance(x,ast.For) and "short_term_fading" in ast.unparse(x)]
    fn.body[fn.body.index(loop)]=ast.parse("assert T==1\nH=bulk(m,n)").body[0]
    fn.body.insert(fn.body.index(next(s for s in fn.body if isinstance(s,ast.AugAssign))),
                   ast.parse("H=bulk(m,n)").body[0])
    tree.body=[fn]
    scope=dict(vars(channel),bulk=bulk)
    exec(compile(tree,source,"exec"),scope)
    return scope[fn.name]


def check_channels(fast):
    for seed in (SEED,SEED+1):
        np.random.seed(seed)
        expected=channel.create_channel_matrix_over_time(100,100,1,2000,"regular")
        state=np.random.get_state()
        np.random.seed(seed)
        got=fast(100,100,1,2000,"regular")
        for x,y in zip(expected,got,strict=True):
            np.testing.assert_array_equal(x,y)
        new=np.random.get_state()
        np.testing.assert_array_equal(state[1],new[1])
        assert state[2:]==new[2:]


def identity(a):
    return sha256(np.ascontiguousarray(a,dtype=np.float32).tobytes()).hexdigest()


def main():
    assert __debug__
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    cache=OUT/"data.json"
    assert not cache.exists()
    start=perf_counter()
    fast=faster()
    check_channels(fast)
    print("two channel parity checks passed",flush=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    with patch.object(data_gen,"create_channel_matrix_over_time",fast):
        data=data_gen.create_data(100,100,1,2000,str(OUT/"data.next"),SPLITS,PM,NOISE,"regular",.06,20)
    db={}
    seen=set()
    for name,total in SPLITS.items():
        ids=[]
        assert len(data[name])==total
        for g in data[name]:
            a=g.weighted_adjacency_l[0]
            gain=a[:100,100:]+a[100:,:100].T
            ids.append(identity(gain.numpy()))
            assert g.num_nodes==100 and torch.equal(g.transmitters_index,torch.arange(100))
        assert len(set(ids))==total and seen.isdisjoint(ids)
        db[name]=ids
        seen.update(ids)
    # Compare only immutable channel IDs, never objective or feasibility labels.
    from experiments.coordination.wireless_external import ORIGIN,PINS
    held=ORIGIN/"held/draws.npz"
    assert sha(held)==PINS["fresh"]
    with np.load(held) as f:
        extra={identity(h.T*(NOISE/PM)) for h in f["h"].astype(float)}
    assert len(extra)==512 and seen.isdisjoint(extra)
    os.replace(OUT/"data.next.json",cache)
    record=dict(splits=SPLITS,seed=SEED,sha=sha(cache),channel_ids=db,held=PINS["fresh"],
                source={k:sha(UP/k) for k in ("core/channel.py","core/data_gen.py","utils.py")},
                script=sha(__file__),seconds=perf_counter()-start)
    (OUT/"data_lock.json").write_text(json.dumps(record))
    print("sealed",len(seen),record["sha"],record["seconds"])


if __name__=="__main__":
    main()

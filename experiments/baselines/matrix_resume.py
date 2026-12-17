"""Recheck high-range trials and resume only the same frozen FSNet run."""
from pathlib import Path
from time import perf_counter
import sys
import torch
from experiments.baselines import matrix_fit as m
from experiments.baselines.matrix_precision import FastDecimal,fs
from experiments.baselines.matrix_eval import evaluate


def stamp():
    return {n:m.sha(Path(__file__).with_name(n+".py")) for n in
            ("matrix_precision","matrix_resume","matrix_fit","fsnet_water")}


def test():
    seed = 0
    file = m.ROOT/"fit/fs_micro0/last.pt"
    state = torch.load(file,map_location="cpu",weights_only=True)
    e = len(state["history"])
    assert e==10 and state["pin"]==m.pin()
    net,_,opts = m.init("fs",seed)
    net.load_state_dict(state["net"])
    opts[0].load_state_dict(state["opts"][0])
    data = m.train_data("micro")
    author = m.load_author_solver(m.AUTHOR)
    torch.manual_seed(261600+100*seed+e)
    stats = fs._decimal_row = FastDecimal(32)
    rows = []
    for i,(ds,task) in enumerate(m.batches("fs_micro",data,e,seed)):
        start = perf_counter()
        info = m.fs_batch(ds,task,net,opts[0],author)
        rows.append(dict(seconds=perf_counter()-start,**info))
        print(i,stats.rows,stats.matched,stats.fallback,info["calls"],flush=True)
        if stats.matched>=32:
            break
    assert stats.matched==32 and stats.maximum>1.e4
    m.save(m.ROOT/"precision_check.json",dict(code=stamp(),epoch=e,rows=rows,precision=vars(stats)))


if __name__=="__main__":
    torch.set_num_threads(1)
    action, = sys.argv[1:]
    assert __debug__
    if action=="test":
        test()
    elif action=="resume":
        assert m.read(m.ROOT/"precision_check.json")["code"]==stamp()
        start = torch.load(m.ROOT/"fit/fs_micro0/last.pt",map_location="cpu",weights_only=True)
        count = len(start["history"])
        assert count>=10
        stats = fs._decimal_row = FastDecimal()
        m.fit("fs_micro",0)
        m.save(m.ROOT/"resumed.json",dict(code=stamp(),epoch=count,precision=vars(stats)))
    elif action=="assess":
        assert m.read(m.ROOT/"precision_check.json")["code"]==stamp()
        fs._decimal_row = FastDecimal()
        evaluate("fs_micro",10)
        m.save(m.ROOT/"precision_eval.json",dict(code=stamp()))
    else:
        raise ValueError(action)

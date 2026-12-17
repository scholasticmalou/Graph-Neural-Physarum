"""Load X19 bare weights directly, without instantiating the X15 policy or E."""
from unittest.mock import patch
from p2_x19_model import ROOT,Shift,old,nn,torch,state,prior,read,sha,Path,save


class Direction(nn.Module):
    decide=old.parent.Frozen.decide

    def __init__(self,seed):
        super().__init__()
        ops=old.parent.ops
        self.core=ops.old.init(seed)
        self.core.readout=ops.GatedReadout(ops.ContrastReadout(self.core.readout))


def load_bare(file,seed):
    params=torch.load(file,map_location="cpu",weights_only=True)
    assert not any("dose" in k for k in params)
    # Shape-only source. All tensors are supplied by this single state dict.
    src=nn.ModuleDict(dict(direction=nn.ModuleDict(dict(base=Direction(seed),
        coord=nn.Sequential(nn.Linear(50,16),nn.SiLU(),nn.Linear(16,1,bias=False)).double())),
        head=nn.Sequential(nn.Linear(12,16),nn.Tanh(),nn.Linear(16,1)).double()))
    net=Shift("bare",seed,src)
    net.load_state_dict(params,strict=True)
    net.audit_modules()
    return net.requires_grad_(False).eval()


def check(seed):
    key=f"bare{seed}"
    folder=ROOT/"fit"/key
    file=folder/"e24.pt"
    assert sha(file)==read(folder/"done.json")["model"]
    original=torch.load
    calls=[]
    def single(path,*args,**kw):
        assert Path(path)==file and not calls
        calls.append(path.name)
        return original(path,*args,**kw)
    with patch.object(torch,"load",single),patch.object(prior,"load",side_effect=AssertionError("old weights")), \
         patch.object(old.parent,"Coordination",side_effect=AssertionError("E instantiated")), \
         patch.object(old.parent,"projections",side_effect=AssertionError("E descriptors")):
        net=load_bare(file,seed)
    assert len(calls)==1
    digest=state(net.state_dict())
    assert sum(t.numel() for t in net.parameters())==27861
    for part in ("small","D","N","event"):
        ref=ROOT/"release"/(key+"_"+part+".json")
        assert sha(ref)==read(ROOT/"release/complete.json")["jobs"][ref.stem]
        assert read(ref)["weight"]==digest
    print(key,digest,calls)
    return dict(model=sha(file),state=digest,reads=calls)


if __name__=="__main__":
    torch.set_num_threads(1)
    save(ROOT/"bare_check.json",dict(code=sha(Path(__file__)),seeds=[check(i) for i in (0,1)]))

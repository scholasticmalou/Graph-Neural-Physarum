"""Read-only interval bounds for the four heads. No data, policies or solves."""
from p2_x19_fit import TRAIN,stamp,torch,read,sha,save,Path


if __name__=="__main__":
    torch.set_num_threads(1)
    doc=read(TRAIN/"sealed.json")
    assert doc["lock"]==stamp() and len(doc["jobs"])==4
    results={}
    for key,signature in doc["jobs"].items():
        folder=TRAIN/key
        assert sha(folder/"done.json")==signature
        path=folder/"e24.pt"
        assert sha(path)==read(folder/"done.json")["model"]
        p=torch.load(path,weights_only=True,map_location="cpu")
        assert any("dose" in k for k in p)==key.startswith("anchor")
        W,b,v,a=[p["head."+k] for k in ("0.weight","0.bias","2.weight","2.bias")]
        radius=W.abs().sum(1)
        low=(v*(b-radius).tanh())
        high=(v*(b+radius).tanh())
        lo=6*(torch.minimum(low,high).sum()+a)
        hi=6*(torch.maximum(low,high).sum()+a)
        results[key]=dict(minimum=lo.item(),maximum=hi.item(),parameters=sum(
             n.numel() for k,n in p.items() if k.startswith("head.")),
             version=sha(path),has_dose=any("dose" in k for k in p),
             matrices=[tensor.tolist() for tensor in (W,b,v,a)])
        print(key,lo.item(),hi.item(),flush=True)
    save(TRAIN/"bounds.json",dict(seal=sha(TRAIN/"sealed.json"),code=sha(Path(__file__)),jobs=results))

"""Post hoc readout-only sensitivity to displayed planned TV and largest relative step."""
import torch
from p2_x14_stats import RUN, STEM, read, sha, np, csv
import sys

rows=[]
for seed in (0,1):
    k=f"state{seed}"
    w=RUN/"fit"/k/"e24.pt"
    assert sha(w)==read(w.with_name("done.json"))["model"]
    params=torch.load(w,weights_only=True,map_location="cpu")
    W,b,V,c=[params[name].numpy() for name in ("0.weight","0.bias","2.weight","2.bias")]
    file=RUN/"release"/(k+".npz")
    assert sha(file)==read(file.with_suffix(".json"))["compact"]
    with np.load(file) as z:
        for key in z.files:
            if not key.endswith("/alpha"):
                continue
            prefix=key.split("/")[0]
            batch,lab=prefix.rsplit("_",1)
            x=z[prefix+"/inputs"]
            a=z[key]
            h=np.tanh(x@W.T+b)
            np.testing.assert_allclose(1/(1+np.exp(-(h@V.T+c)[...,0])),a,atol=1.e-12,rtol=0)
            # log multiplier of the two displayed amplitudes, all other channels fixed.
            dx=x[...,1:3]*(1-x[...,1:3]**2)
            slope=(a*(1-a))[...,None]*(((1-h*h)*V[0])@W[:,1:3])*dx
            def rescale(eps):
                inp=x.copy()
                part=inp[...,1:3]
                part*=np.exp(eps)/np.sqrt(1.+np.expm1(2*eps)*part**2)
                return 1/(1+np.exp(-(np.tanh(inp@W.T+b)@V.T+c)[...,0]))
            eps=1.e-5
            joint=slope.sum(2)
            fd=(rescale(eps)-rescale(-eps))/(2*eps)
            np.testing.assert_allclose(joint,fd,atol=1.e-9,rtol=1.e-7)
            s=z[prefix+"/ok"]
            for name,sel in (("all",np.ones_like(a,dtype=bool)),("exit",s[:-1]&~s[1:]),
                             ("keep",s[:-1]&s[1:]),("bad",~s[:-1])):
                rows.append(dict(seed=seed,batch=batch,side=lab,region=name,n=int(sel.sum()),
                                 rise=int((joint[sel]>1.e-10).sum()),fall=int((joint[sel]<-1.e-10).sum()),
                                 d_tv=slope[...,0][sel].sum(),d_peak=slope[...,1][sel].sum(),
                                 error=np.abs(joint-fd).max()))
dest=RUN/(sys.argv[1] if len(sys.argv)>1 else "report")
with (dest/(STEM+"_SLOPE.csv")).open("w",encoding="utf8",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
print("Finite difference max",max(r["error"] for r in rows))

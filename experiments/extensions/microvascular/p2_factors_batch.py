"""Frozen E0 gradient census: distinguish global influence from in-batch dominance."""
from pathlib import Path
import sys

import numpy as np
from p2_suffix import X3,read,write,sha,table


def cosine(a,b):
    scale=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    return np.divide((a*b).sum(-1),scale,out=np.zeros_like(scale),where=scale>1.e-15)


def inspect(rr,history,rule):
    tags={(v["graph"],v["edge"],v["side"]):j for j,v in enumerate(rr)}
    assert len(tags)==504
    gradient=np.asarray([v[rule]["param"] for v in rr])
    batches=[]
    for step in history:
        events=dict(step["event"])
        batches.append([tags[i,events.get(j,-1),side] for side in ("D","N") for j,i in enumerate(step["ids"])])
    idx=np.asarray(batches)
    repeats=np.bincount(idx.reshape(-1),minlength=len(rr))
    assert np.all(repeats==[v["repeats"] for v in rr])
    x=gradient[idx]
    mass=np.linalg.norm(x,axis=-1)
    batch=x.mean(1)
    norm=np.linalg.norm(batch,axis=-1)
    clip=np.minimum(1.,1./(norm+1.e-6))
    share=mass.max(1)/mass.sum(1)
    peak=np.linalg.norm(gradient,axis=1).argmax()
    reduced=gradient.copy()
    reduced[peak]=0.
    opposing=cosine(x[:,:4],x[:,4:])
    def ratio(weight):
        n=np.bincount(idx.reshape(-1),weights=(mass*weight[:,None]).reshape(-1))
        return (n/n.sum()).max()
    # The whole-batch clip rescales all contributions by the same positive factor.
    np.testing.assert_allclose(cosine(batch,batch*clip[:,None]),1.,atol=1.e-12)
    nz=(idx==peak).any(1)
    signal=cosine(batch[nz],reduced[idx[nz]].mean(1))
    rec=rr[peak]
    return dict(top_graph=rec["graph"],top_side=rec["side"],top_edge=rec["edge"],
         repeated=int(nz.sum()),clip=int((norm>1.).sum()),raw=ratio(np.ones_like(norm)),after=ratio(clip),
         batch50=int((share>.5).sum()),batch90=int((share>.9).sum()),median_share=float(np.median(share)),
         peak_shares=share[nz].tolist(),peak_cos_without=signal.tolist(),
         cn=float(np.median(opposing)),opposing=int((opposing<0.).sum()),
         negative=int((np.einsum("bik,bk->bi",x,batch)<0.).sum()),first=float(norm[0]))


def main(root):
    out={}
    release=[]
    for f,h in read(root/"audit_files.json").items():
        assert sha(root/f)==h
        pack=read(root/f)
        arm,seed=pack["arm"],pack["seed"]
        history=read(X3/f"{arm}{seed}/history.json")
        for mode in ("o","p"):
            k=f"{mode}_{arm}{seed}"
            data=pack["trajectories"][mode]
            pred={}
            for rule in ("old","time","tol"):
                a=inspect(data,history,rule)
                if rule=="old":
                    expected=read(root/k/"history.json")[0]["grad"]
                    assert abs(a["first"]-expected)<1.e-6
                b=pack["reports"][mode][rule]
                a.update(theta_top=b["theta"]["top1"],rho_top1pct=b["positive"]["top1pct"],
                         head_top=b["head"]["top1"],head_top1pct=b["head"]["top1pct"])
                for side in ("D","N"):
                    for group in ("first","acute","before","fall"):
                        for name in ("n","up","down"):
                            a[f"{side}_{group}_{name}"]=b[side][group][name]
                pred[rule]=a
                release.append(dict(label=k,loss=rule,**{q:v for q,v in a.items() if not isinstance(v,list)}))
                if mode=="p":
                    print(k,rule,round(a["head_top"],3),round(a["after"],3),a["clip"],
                          a["batch50"],a["batch90"],a["peak_shares"],a["peak_cos_without"])
            out[k]=pred
    table(root/"batch.csv",release)
    write(root/"batch.json",dict(cells=out,script=sha(Path(__file__)),source=sha(root/"audit_files.json"),
                                  data=sha(root/"batch.csv")))


if __name__=="__main__":
    main(Path(sys.argv[1]))
